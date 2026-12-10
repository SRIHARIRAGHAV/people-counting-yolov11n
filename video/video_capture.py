"""Threaded video capture for USB, recorded video and RTSP sources."""

from __future__ import annotations

import queue
import threading
import time
import os
from pathlib import Path
from typing import Any, Optional

try:
    import cv2
except ImportError:
    cv2 = None


class VideoCapture:
    """Capture frames in a background thread and expose a bounded latest-frame queue."""

    @staticmethod
    def validate_source(source: Any, source_type: str) -> str:
        source_type = str(source_type).lower()
        source_text = str(source)
        if source_type == "video":
            path = Path(source_text).expanduser()
            if not path.is_file():
                raise ValueError(f"Recorded video source does not exist: {path}")
        elif source_type == "usb":
            try:
                int(source_text)
            except (TypeError, ValueError) as exc:
                raise ValueError("USB camera source must be a numeric camera index.") from exc
        elif source_type == "rtsp":
            if not source_text.lower().startswith("rtsp://"):
                raise ValueError("RTSP source must begin with rtsp://.")
        else:
            raise ValueError("Source type must be video, usb, or rtsp.")
        return source_text

    def __init__(self, config: dict[str, Any]):
        video = config.get("video", {})
        source = video.get("source", "0")
        source_type = str(video.get("source_type", "usb")).lower()
        if source_type == "usb":
            try:
                source_value: Any = int(source)
            except (TypeError, ValueError):
                source_value = source
        else:
            source_value = source

        self.source = source_value
        self.source_type = source_type
        self.reconnect_seconds = float(video.get("rtsp_reconnect_seconds", 3.0))
        self.queue_size = max(1, int(video.get("queue_size", 3)))
        self.max_frame_age_seconds = float(video.get("max_frame_age_seconds", 0.5))
        self.resize_width = int(video.get("resize_width", 0))
        self.resize_height = int(video.get("resize_height", 0))
        self.queue: queue.Queue[tuple[float, Any]] = queue.Queue(maxsize=self.queue_size)
        self.capture: Optional[Any] = None
        self._capture_lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.running = False
        self.opened = False
        self.capture_fps = 0.0
        self.backend_name = "default"
        self.last_error: Optional[str] = None
        self._usb_backend_index = 0

    def start(self) -> bool:
        if cv2 is None:
            raise RuntimeError("OpenCV is required. Install opencv-python manually.")
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.opened and not self.queue.empty():
                return True
            if not self.running:
                return False
            time.sleep(0.05)
        if self.opened and not self.queue.empty():
            return True
        if self.source_type == "usb":
            self.last_error = f"Could not open USB camera index {self.source} or read a valid frame."
        self.release()
        return False

    def _open_capture(self) -> bool:
        with self._capture_lock:
            previous_capture, self.capture = self.capture, None
            self.opened = False
        if previous_capture is not None:
            previous_capture.release()

        candidates: list[tuple[Optional[int], str]] = [(None, "default")]
        if self.source_type == "usb" and os.name == "nt":
            candidates = [
                (getattr(cv2, "CAP_DSHOW", None), "DirectShow"),
                (getattr(cv2, "CAP_MSMF", None), "Media Foundation"),
            ]
            candidates = [(backend, name) for backend, name in candidates if backend is not None]
            if not candidates:
                candidates = [(None, "default")]
            if self._usb_backend_index:
                candidates = candidates[self._usb_backend_index:] + candidates[:self._usb_backend_index]

        for backend, backend_name in candidates:
            capture = None
            try:
                capture = (
                    cv2.VideoCapture(self.source)
                    if backend is None
                    else cv2.VideoCapture(self.source, backend)
                )
                if capture.isOpened():
                    if self.resize_width > 0:
                        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resize_width)
                    if self.resize_height > 0:
                        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resize_height)
                    with self._capture_lock:
                        if not self.running:
                            capture.release()
                            return False
                        self.capture = capture
                        self.backend_name = backend_name
                        self.opened = True
                        self.last_error = None
                    return True
            except cv2.error:
                pass
            if capture is not None:
                capture.release()

        self.opened = False
        if self.source_type == "usb":
            self.last_error = f"Could not open USB camera index {self.source}."
        return False

    def _capture_loop(self) -> None:
        frame_count = 0
        fps_start = time.monotonic()
        if not self._open_capture():
            while self.running and self.source_type == "rtsp":
                time.sleep(self.reconnect_seconds)
                if self._open_capture():
                    break

        while self.running:
            with self._capture_lock:
                capture = self.capture
                is_opened = capture is not None and capture.isOpened()
                self.opened = bool(is_opened)

            if not self.running:
                break

            if not is_opened:
                if self.source_type in {"rtsp", "usb"}:
                    time.sleep(self.reconnect_seconds)
                    if self.running:
                        self._open_capture()
                else:
                    break
                continue

            try:
                ok, frame = capture.read()
            except cv2.error:
                if not self.running:
                    break
                ok, frame = False, None
            if not ok:
                self.opened = False
                if self.source_type == "rtsp":
                    time.sleep(self.reconnect_seconds)
                    if self.running:
                        self._open_capture()
                elif self.source_type == "usb":
                    self._advance_usb_backend()
                    time.sleep(self.reconnect_seconds)
                    if self.running:
                        self._open_capture()
                else:
                    break
                continue

            if self.resize_width > 0 and self.resize_height > 0:
                frame = cv2.resize(
                    frame,
                    (self.resize_width, self.resize_height),
                    interpolation=cv2.INTER_AREA,
                )

            timestamp = time.monotonic()
            item = (timestamp, frame)
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(item)
                except queue.Full:
                    pass

            frame_count += 1
            elapsed = timestamp - fps_start
            if elapsed >= 1.0:
                self.capture_fps = frame_count / elapsed
                frame_count = 0
                fps_start = timestamp

    def read(self) -> tuple[bool, Optional[Any]]:
        try:
            timestamp, frame = self.queue.get(timeout=0.05)
        except queue.Empty:
            return False, None
        if (
            self.source_type != "video"
            and time.monotonic() - timestamp > self.max_frame_age_seconds
        ):
            try:
                timestamp, frame = self.queue.get_nowait()
            except queue.Empty:
                return False, None
        return True, frame

    def release(self) -> None:
        self.running = False
        with self._capture_lock:
            capture, self.capture = self.capture, None
            self.opened = False
        if capture is not None:
            capture.release()
        if self.thread is not None:
            self.thread.join(timeout=max(1.0, self.reconnect_seconds + 1.0))
            self.thread = None
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

    def _advance_usb_backend(self) -> None:
        if self.source_type != "usb" or os.name != "nt" or cv2 is None:
            return
        backend_count = sum(
            getattr(cv2, name, None) is not None
            for name in ("CAP_DSHOW", "CAP_MSMF")
        )
        if backend_count > 1:
            self._usb_backend_index = (self._usb_backend_index + 1) % backend_count
