"""Annotated OpenCV video display and writer."""

from __future__ import annotations

import queue
import threading
import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np


class VideoDisplay:
    """Render detections, tracks, counting line and live statistics."""

    def __init__(self, config: dict[str, Any]):
        video = config.get("video", {})
        counting = config.get("counting", {})
        line = counting.get("line", {})
        self.point_a = tuple(int(value) for value in line.get("point_a", [320, 360]))
        self.point_b = tuple(int(value) for value in line.get("point_b", [320, 720]))
        self.display_enabled = bool(video.get("display_enabled", True))
        self.output_enabled = bool(video.get("output_enabled", True))
        self.output_path = str(video.get("output_path", "People_Counting/outputs/videos/people_counting.mp4"))
        self.output_codec = str(video.get("output_codec", "mp4v"))
        self.output_async = bool(video.get("output_async", True))
        self.output_queue_size = max(1, int(video.get("output_queue_size", 3)))
        self.display_every_n_frames = max(1, int(video.get("display_every_n_frames", 1)))
        self.output_fps = float(video.get("output_fps", 30.0))
        self.camera_id = str(counting.get("camera_id", "camera_01"))
        self.source_label = str(video.get("source_label", video.get("source_type", "source")))
        self.source_type = str(video.get("source_type", "")).lower()
        self.status = "PROCESSING" if self.source_type == "video" else "LIVE"
        self.writer: Optional[Any] = None
        self.writer_size: Optional[tuple[int, int]] = None
        self.writer_fps = self.output_fps
        self._partial_output_path: Optional[Path] = None
        self.recording_complete = False
        self._output_queue: queue.Queue[Any] = queue.Queue(
            maxsize=self.output_queue_size
        )
        self._writer_thread: Optional[threading.Thread] = None
        self._writer_running = False
        self.writer_error: Optional[str] = None
        self.window_error: Optional[str] = None
        self.frames_written = 0
        self._display_frame_index = 0

    def needs_rendering(self) -> bool:
        return bool(self.display_enabled or self.output_enabled)

    @staticmethod
    def _prepare_bgr_frame(frame: Any) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Video frame must be a non-empty NumPy array.")
        if frame.dtype != np.uint8:
            raise ValueError("Video frame must use uint8 pixel values.")
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3:
            raise ValueError("Video frame must be grayscale or a BGR/BGRA image.")
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.shape[2] != 3:
            raise ValueError("Video frame must have 3 BGR or 4 BGRA channels.")
        return frame

    def select_counting_line(
        self,
        frame: np.ndarray,
    ) -> Optional[tuple[tuple[int, int], tuple[int, int]]]:
        if cv2 is None:
            raise RuntimeError("OpenCV is required to select the counting line.")
        image = self._prepare_bgr_frame(frame)
        height, width = image.shape[:2]
        state: dict[str, Any] = {
            "start": None,
            "end": None,
            "drawing": False,
            "complete": False,
            "message": "Click and drag to draw the counting line.",
        }
        window_name = "Configure Counting Line"

        def clamp_point(x: int, y: int) -> tuple[int, int]:
            return min(max(int(x), 0), width - 1), min(max(int(y), 0), height - 1)

        def on_mouse(event: int, x: int, y: int, _flags: int, data: dict[str, Any]) -> None:
            point = clamp_point(x, y)
            if event == cv2.EVENT_LBUTTONDOWN:
                data["start"] = point
                data["end"] = point
                data["drawing"] = True
                data["complete"] = False
                data["message"] = "Release to finish the line; ENTER confirms, R redraws."
            elif event == cv2.EVENT_MOUSEMOVE and data["drawing"]:
                data["end"] = point
            elif event == cv2.EVENT_LBUTTONUP and data["drawing"]:
                data["end"] = point
                data["drawing"] = False
                data["complete"] = True
                data["message"] = "ENTER confirms the line; R redraws."

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, on_mouse, state)
        try:
            while True:
                canvas = image.copy()
                if state["start"] is not None and state["end"] is not None:
                    cv2.line(canvas, state["start"], state["end"], (0, 220, 255), 3)
                    cv2.circle(canvas, state["start"], 6, (0, 220, 0), -1)
                    cv2.circle(canvas, state["end"], 6, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    state["message"],
                    (16, min(32, height - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    return None
                if key in (ord("r"), ord("R")):
                    state.update(
                        start=None,
                        end=None,
                        drawing=False,
                        complete=False,
                        message="Click and drag to redraw the counting line.",
                    )
                elif key in (10, 13):
                    start = state["start"]
                    end = state["end"]
                    if (
                        state["complete"]
                        and start is not None
                        and end is not None
                        and math.dist(start, end) > 0
                    ):
                        self.point_a = start
                        self.point_b = end
                        return start, end
                    state["message"] = (
                        "Invalid line. Drag between two different points, then press ENTER."
                    )
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        return None
                except cv2.error:
                    return None
        finally:
            cv2.destroyWindow(window_name)

    def initialize_writer(self, frame: np.ndarray, fps: float | None = None) -> None:
        if not self.output_enabled:
            return
        if cv2 is None:
            raise RuntimeError("OpenCV is required. Install opencv-python manually.")
        frame = self._prepare_bgr_frame(frame)
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Output video dimensions must be positive.")
        self.writer_size = (width, height)
        selected_fps = self.output_fps if fps is None else float(fps)
        if not math.isfinite(selected_fps) or selected_fps <= 0:
            raise ValueError("Output video FPS must be a positive finite number.")
        self.writer_fps = selected_fps

        output_path = Path(self.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = output_path.with_name(
                f"{output_path.stem}_{timestamp}{output_path.suffix}"
            )
            self.output_path = str(output_path)
        partial_path = output_path.with_name(
            f"{output_path.stem}.{uuid.uuid4().hex}.partial{output_path.suffix}"
        )
        self._partial_output_path = partial_path
        fourcc = cv2.VideoWriter_fourcc(*self.output_codec)
        writer = cv2.VideoWriter(
            str(partial_path),
            fourcc,
            self.writer_fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not open output video: {self.output_path}")
        self.writer = writer
        self.recording_complete = False

    def _writer_loop(
        self,
        output_path: str,
        fourcc: int,
        fps: float,
        size: tuple[int, int],
    ) -> None:
        writer = cv2.VideoWriter(output_path, fourcc, fps, size)
        if not writer.isOpened():
            self.writer_error = f"Could not open output video: {output_path}"
            return
        self.writer = writer
        while self._writer_running or not self._output_queue.empty():
            try:
                frame = self._output_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            writer.write(frame)
        writer.release()

    def draw(
        self,
        frame: np.ndarray,
        tracks: Iterable[Any],
        entries: int,
        exits: int,
        occupancy: int,
        processing_fps: float,
        inference_fps: float,
        device: str,
        session_entries: int = 0,
        session_exits: int = 0,
    ) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("OpenCV is required to draw video annotations.")
        annotated = self._prepare_bgr_frame(frame).copy()
        track_list = list(tracks)
        for track in track_list:
            x1, y1, x2, y2 = (int(value) for value in track.box)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
            label = f"ID {track.track_id}  {track.confidence:.2f}"
            cv2.putText(annotated, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        height, width = annotated.shape[:2]
        panel_height = min(64, height)
        panel = annotated.copy()
        cv2.rectangle(panel, (0, 0), (width, panel_height), (20, 29, 42), -1)
        metrics_top = max(panel_height, height - 112)
        if metrics_top < height:
            cv2.rectangle(panel, (0, metrics_top), (width, height), (20, 29, 42), -1)
        cv2.addWeighted(panel, 0.88, annotated, 0.12, 0, annotated)

        cv2.putText(
            annotated,
            "PEOPLE COUNTING SYSTEM",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 248, 252),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            self.source_label[:42],
            (18, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (170, 190, 210),
            1,
            cv2.LINE_AA,
        )
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            annotated,
            timestamp,
            (width - 205, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 220, 232),
            1,
            cv2.LINE_AA,
        )
        status_color = (60, 210, 110) if self.status == "LIVE" else (50, 180, 245)
        cv2.putText(
            annotated,
            self.status,
            (width - 110, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            2,
            cv2.LINE_AA,
        )
        active_ids = ", ".join(str(track.track_id) for track in track_list[:8])
        metrics = [
            ("CURRENT OCCUPANCY", str(occupancy), ""),
            ("TOTAL ENTRIES", str(entries), f"Session +{session_entries}"),
            ("TOTAL EXITS", str(exits), f"Session +{session_exits}"),
            ("ACTIVE PERSONS", str(len(track_list)), f"IDs {active_ids or '-'}"),
            ("PROCESSING FPS", f"{processing_fps:.1f}", f"Inference {inference_fps:.1f}"),
        ]
        start_x = 18
        available_width = max(1, width - start_x - 18)
        card_width = available_width / len(metrics)
        for index, (label, value, detail) in enumerate(metrics):
            x = int(start_x + index * card_width)
            cv2.putText(
                annotated,
                label,
                (x, min(height - 78, metrics_top + 23)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 174, 196),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                value,
                (x, min(height - 47, metrics_top + 54)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (245, 248, 252),
                2,
                cv2.LINE_AA,
            )
            if detail:
                cv2.putText(
                    annotated,
                    detail[:25],
                    (x, min(height - 18, metrics_top + 83)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (170, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
        cv2.line(annotated, self.point_a, self.point_b, (0, 220, 255), 3)
        cv2.circle(annotated, self.point_a, 6, (0, 220, 0), -1)
        cv2.circle(annotated, self.point_b, 6, (0, 0, 255), -1)
        return annotated

    def show(self, frame: np.ndarray) -> bool:
        if cv2 is None:
            raise RuntimeError("OpenCV is required to display or record video.")
        frame = self._prepare_bgr_frame(frame)
        if self.writer_size is not None and (
            frame.shape[1], frame.shape[0]
        ) != self.writer_size:
            raise ValueError(
                f"Output frame dimensions changed: expected {self.writer_size}, "
                f"received {(frame.shape[1], frame.shape[0])}."
            )
        if self.output_async and self._writer_running:
            try:
                self._output_queue.put_nowait(frame.copy())
            except queue.Full:
                try:
                    self._output_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._output_queue.put_nowait(frame.copy())
                except queue.Full:
                    pass
        elif self.writer is not None:
            self.writer.write(frame)
            self.frames_written += 1
        elif self.output_enabled:
            raise RuntimeError("Output recording is enabled but the video writer is not initialized.")
        if self.display_enabled:
            self._display_frame_index += 1
            if (
                self._display_frame_index % self.display_every_n_frames != 0
            ):
                return False
            cv2.imshow("People Counting", frame)
            key_pressed = cv2.waitKey(1) & 0xFF
            try:
                window_visible = cv2.getWindowProperty(
                    "People Counting",
                    cv2.WND_PROP_VISIBLE,
                )
            except cv2.error:
                window_visible = 0
            return key_pressed == ord("q") or window_visible < 1
        return False

    def release(self) -> None:
        try:
            self._writer_running = False
            if self._writer_thread is not None:
                self._writer_thread.join(timeout=2.0)
                self._writer_thread = None
            if self.writer is not None:
                writer, self.writer = self.writer, None
                writer.release()
            if self.output_enabled and self._partial_output_path is not None:
                self._verify_and_publish_output()
        except OSError as exc:
            self.writer_error = f"Output recording verification failed: {exc}"
        except Exception as exc:
            if cv2 is None or not isinstance(exc, cv2.error):
                raise
            self.writer_error = f"Output recording verification failed: {exc}"
        finally:
            if cv2 is not None:
                try:
                    cv2.destroyAllWindows()
                except cv2.error as exc:
                    self.window_error = f"Could not close OpenCV windows: {exc}"

    def _verify_and_publish_output(self) -> None:
        partial_path = self._partial_output_path
        self._partial_output_path = None
        if partial_path is None:
            return
        if self.frames_written < 1 or not partial_path.is_file() or partial_path.stat().st_size == 0:
            self.writer_error = "Output recording is incomplete: no decodable frames were written."
            return

        capture = cv2.VideoCapture(str(partial_path))
        if not capture.isOpened():
            capture.release()
            self.writer_error = "Output recording could not be reopened for verification."
            return

        decoded_frames = 0
        dimensions_valid = True
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                decoded_frames += 1
                if (
                    frame.ndim != 3
                    or frame.shape[2] != 3
                    or (frame.shape[1], frame.shape[0]) != self.writer_size
                ):
                    dimensions_valid = False
                    break
            reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
            reported_size = (
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        finally:
            capture.release()

        frame_tolerance = max(1, int(self.frames_written * 0.01))
        if (
            decoded_frames < 1
            or not dimensions_valid
            or reported_size != self.writer_size
            or not math.isfinite(reported_fps)
            or abs(reported_fps - self.writer_fps) > max(0.1, self.writer_fps * 0.01)
            or abs(decoded_frames - self.frames_written) > frame_tolerance
            or (reported_frames > 0 and abs(reported_frames - decoded_frames) > frame_tolerance)
        ):
            self.writer_error = (
                "Output recording verification failed "
                f"(written={self.frames_written}, decoded={decoded_frames}, "
                f"reported={reported_frames}, size={reported_size}, fps={reported_fps:.3f})."
            )
            return

        final_path = Path(self.output_path)
        while final_path.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            final_path = final_path.with_name(
                f"{final_path.stem}_{timestamp}{final_path.suffix}"
            )
        try:
            partial_path.rename(final_path)
        except OSError as exc:
            self.writer_error = f"Could not publish verified output video: {exc}"
            return
        self.output_path = str(final_path)
        self.recording_complete = True
        self.writer_error = None
