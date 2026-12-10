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

    @staticmethod
    def _letterbox_frame(
        frame: np.ndarray,
        max_width: int,
        max_height: int,
    ) -> tuple[np.ndarray, float, int, int]:
        image = VideoDisplay._prepare_bgr_frame(frame)
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Display frame dimensions must be positive.")
        max_width = max(1, int(max_width))
        max_height = max(1, int(max_height))
        if width <= max_width and height <= max_height:
            return image.copy(), 1.0, 0, 0
        scale = min(
            1.0,
            max_width / float(width),
            max_height / float(height),
        )
        scaled_width = max(1, int(round(width * scale)))
        scaled_height = max(1, int(round(height * scale)))
        scaled = cv2.resize(
            image,
            (scaled_width, scaled_height),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        if scale < 1.0:
            canvas_width = max_width
            canvas_height = max_height
        else:
            canvas_width = scaled_width
            canvas_height = scaled_height
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        offset_x = (canvas_width - scaled_width) // 2
        offset_y = (canvas_height - scaled_height) // 2
        canvas[offset_y:offset_y + scaled_height, offset_x:offset_x + scaled_width] = scaled
        return canvas, scale, offset_x, offset_y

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
        display_image, scale, offset_x, offset_y = self._letterbox_frame(
            image,
            max_width=1280,
            max_height=720,
        )
        state["scale"] = scale
        state["offset_x"] = offset_x
        state["offset_y"] = offset_y

        def clamp_point(x: int, y: int) -> tuple[int, int]:
            return min(max(int(x), 0), width - 1), min(max(int(y), 0), height - 1)

        def display_to_source(x: int, y: int) -> tuple[int, int]:
            source_x = int(round((x - offset_x) / scale))
            source_y = int(round((y - offset_y) / scale))
            return clamp_point(source_x, source_y)

        def source_to_display(point: tuple[int, int]) -> tuple[int, int]:
            return (
                int(round(point[0] * scale + offset_x)),
                int(round(point[1] * scale + offset_y)),
            )

        def on_mouse(event: int, x: int, y: int, _flags: int, data: dict[str, Any]) -> None:
            point = display_to_source(x, y)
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
                canvas = display_image.copy()
                if state["start"] is not None and state["end"] is not None:
                    start_display = source_to_display(state["start"])
                    end_display = source_to_display(state["end"])
                    cv2.line(canvas, start_display, end_display, (0, 220, 255), 3)
                    cv2.circle(canvas, start_display, 6, (0, 220, 0), -1)
                    cv2.circle(canvas, end_display, 6, (0, 0, 255), -1)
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
        if output_path.suffix.lower() != ".mp4":
            output_path = output_path.with_suffix(".mp4")
            self.output_path = str(output_path)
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
        if self.output_async:
            self._writer_running = True
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="people-counting-video-writer",
                daemon=True,
            )
            self._writer_thread.start()

    def _writer_loop(self) -> None:
        writer = self.writer
        if writer is None:
            return
        while self._writer_running or not self._output_queue.empty():
            try:
                frame = self._output_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                valid_frame = self._prepare_bgr_frame(frame)
                if (valid_frame.shape[1], valid_frame.shape[0]) != self.writer_size:
                    raise ValueError("Async output frame dimensions do not match the writer.")
                writer.write(valid_frame)
                self.frames_written += 1
            except (RuntimeError, ValueError, cv2.error) as exc:
                self.writer_error = f"Could not write output video: {exc}"
                break
        writer.release()
        if self.writer is writer:
            self.writer = None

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
        cv2.line(annotated, self.point_a, self.point_b, (0, 220, 255), 3)
        cv2.circle(annotated, self.point_a, 6, (0, 220, 0), -1)
        cv2.circle(annotated, self.point_b, 6, (0, 0, 255), -1)

        panel_width = min(430, max(280, width - 20))
        panel_height = 112
        panel_candidates = [
            (10, 10),
            (max(10, width - panel_width - 10), 10),
            (10, max(10, height - panel_height - 10)),
            (
                max(10, width - panel_width - 10),
                max(10, height - panel_height - 10),
            ),
        ]
        def region_score(point: tuple[int, int]) -> int:
            px, py = point
            return (
                px <= self.point_a[0] <= px + panel_width
                and py <= self.point_a[1] <= py + panel_height
            ) + (
                px <= self.point_b[0] <= px + panel_width
                and py <= self.point_b[1] <= py + panel_height
            )
        panel_x, panel_y = min(panel_candidates, key=lambda candidate: (
            region_score(candidate),
            abs(candidate[0] - (width // 2)) + abs(candidate[1] - (height // 2)),
        ))
        panel = annotated.copy()
        cv2.rectangle(
            panel,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (20, 29, 42),
            -1,
        )
        cv2.addWeighted(panel, 0.82, annotated, 0.18, 0, annotated)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            annotated,
            "PEOPLE COUNTING",
            (panel_x + 12, panel_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (245, 248, 252),
            1,
            cv2.LINE_AA,
        )
        status_color = (60, 210, 110) if self.status == "LIVE" else (50, 180, 245)
        cv2.putText(
            annotated,
            self.status,
            (panel_x + panel_width - 62, panel_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            self.source_label[:34],
            (panel_x + 12, panel_y + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (170, 190, 210),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            timestamp,
            (panel_x + panel_width - 160, panel_y + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (210, 220, 232),
            1,
            cv2.LINE_AA,
        )
        active_ids = ", ".join(str(track.track_id) for track in track_list[:8])
        metrics = [
            ("CURRENT OCCUPANCY", str(occupancy), ""),
            ("SESSION ENTRIES", str(session_entries), f"Lifetime {entries}"),
            ("SESSION EXITS", str(session_exits), f"Lifetime {exits}"),
            ("ACTIVE PERSONS", str(len(track_list)), f"IDs {active_ids or '-'}"),
            ("PROCESSING FPS", f"{processing_fps:.1f}", f"Inference {inference_fps:.1f}"),
        ]
        start_x = panel_x + 10
        available_width = max(1, panel_width - 20)
        card_width = available_width / len(metrics)
        for index, (label, value, detail) in enumerate(metrics):
            x = int(start_x + index * card_width)
            cv2.putText(
                annotated,
                label,
                (x, panel_y + 61),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (150, 174, 196),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                value,
                (x, panel_y + 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (245, 248, 252),
                1,
                cv2.LINE_AA,
            )
            if detail:
                cv2.putText(
                    annotated,
                    detail[:25],
                    (x, panel_y + 101),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.28,
                    (170, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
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
                self._output_queue.put(frame.copy(), timeout=0.05)
            except queue.Full:
                if self.writer_error is None:
                    self.writer_error = "Output writer queue is full; frame dropped."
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
            display_frame, _scale, _offset_x, _offset_y = self._letterbox_frame(
                frame,
                max_width=1280,
                max_height=720,
            )
            cv2.namedWindow("People Counting", cv2.WINDOW_AUTOSIZE)
            cv2.imshow("People Counting", display_frame)
            key_pressed = cv2.waitKey(1) & 0xFF
            try:
                window_visible = cv2.getWindowProperty(
                    "People Counting",
                    cv2.WND_PROP_VISIBLE,
                )
            except cv2.error:
                window_visible = 0
            return key_pressed in (ord("q"), ord("Q"), 27) or window_visible < 1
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
        def discard_partial(reason: str) -> None:
            try:
                if partial_path.exists():
                    partial_path.unlink()
            except OSError as exc:
                reason = f"{reason}; could not remove partial file: {exc}"
            self.writer_error = reason

        if self.frames_written < 1 or not partial_path.is_file() or partial_path.stat().st_size == 0:
            discard_partial(
                "Output recording is incomplete: no decodable frames were written."
            )
            return

        capture = cv2.VideoCapture(str(partial_path))
        if not capture.isOpened():
            capture.release()
            discard_partial("Output recording could not be reopened for verification.")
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
            discard_partial(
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
