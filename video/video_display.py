"""Annotated OpenCV video display and writer."""

from __future__ import annotations

import queue
import threading
import math
import time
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
        self.entry_direction = str(counting.get("entry_direction", "a_to_b")).lower()
        if self.entry_direction not in {"a_to_b", "b_to_a"}:
            self.entry_direction = "a_to_b"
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
        self.playback_source_fps = 0.0
        self._playback_next_time: Optional[float] = None

    def configure_playback(self, source_fps: float, source_type: str) -> None:
        self.playback_source_fps = (
            float(source_fps) if str(source_type).lower() == "video" and source_fps > 0 else 0.0
        )
        self._playback_next_time = None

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
            "message": "Draw line. Press 1 (A->B entry) or 2 (B->A entry), then ENTER.",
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
                elif key == ord("1"):
                    self.entry_direction = "a_to_b"
                    state["message"] = "Calibration: movement A to B is ENTRY."
                elif key == ord("2"):
                    self.entry_direction = "b_to_a"
                    state["message"] = "Calibration: movement B to A is ENTRY."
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

    @staticmethod
    def _clamp(value: float, minimum: float, maximum: float) -> float:
        return max(minimum, min(maximum, value))

    def _text_fits(
        self,
        text: str,
        width: int,
        font_scale: float,
        thickness: int = 1,
    ) -> bool:
        if cv2 is None:
            return True
        (text_width, _), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )
        return text_width <= max(1, width)

    def _fit_text(
        self,
        text: str,
        available_width: int,
        font_scale: float,
        minimum_scale: float,
        thickness: int = 1,
    ) -> tuple[str, float]:
        fitted_scale = max(minimum_scale, font_scale)
        if self._text_fits(text, available_width, fitted_scale, thickness):
            return text, fitted_scale
        while fitted_scale > minimum_scale:
            fitted_scale = max(minimum_scale, fitted_scale - 0.02)
            if self._text_fits(text, available_width, fitted_scale, thickness):
                return text, fitted_scale
        ellipsis = "..."
        candidate = text
        while len(candidate) > 1:
            candidate = candidate[:-1]
            truncated = candidate.rstrip() + ellipsis
            if self._text_fits(truncated, available_width, minimum_scale, thickness):
                return truncated, minimum_scale
        return ellipsis, minimum_scale

    def _calculate_overlay_layout(
        self,
        frame_width: int,
        frame_height: int,
        source_label: str,
        timestamp: str,
        metrics: list[tuple[str, str, str]],
    ) -> dict[str, Any]:
        frame_width = max(1, int(frame_width))
        frame_height = max(1, int(frame_height))
        margin = max(6, min(12, int(round(min(frame_width, frame_height) * 0.02))))
        panel_width = min(frame_width - 2 * margin, 760)
        panel_width = max(1, panel_width)
        panel_x = margin
        panel_y = margin

        scale = self._clamp(
            min(frame_width / 1280.0, frame_height / 720.0),
            0.55,
            1.15,
        )
        header_scale = self._clamp(0.48 * scale, 0.38, 0.65)
        label_scale = self._clamp(0.27 * scale, 0.22, 0.38)
        value_scale = self._clamp(0.52 * scale, 0.38, 0.68)
        detail_scale = self._clamp(0.27 * scale, 0.22, 0.34)

        if panel_width >= 700:
            column_count = 5
        elif panel_width >= 480:
            column_count = 3
        else:
            column_count = 2
        row_count = int(math.ceil(len(metrics) / float(column_count)))
        header_height = max(44, min(64, int(round(56 * scale))))
        row_height = (
            max(52, min(78, int(round(68 * scale))))
            if column_count == 5
            else max(44, min(64, int(round(52 * scale))))
        )
        panel_height = header_height + row_count * row_height + 12
        panel_height = min(panel_height, frame_height - 2 * margin)
        panel_height = max(1, panel_height)

        panel_x = min(max(0, panel_x), max(0, frame_width - panel_width))
        panel_y = min(max(0, panel_y), max(0, frame_height - panel_height))
        padding = max(8, int(round(10 * scale)))

        status_color = (60, 210, 110) if self.status == "LIVE" else (50, 180, 245)
        title = "PEOPLE COUNTING"
        title, title_scale = self._fit_text(
            title,
            max(60, panel_width // 3),
            header_scale,
            0.38,
            1,
        )
        status, status_scale = self._fit_text(
            self.status,
            max(45, panel_width // 8),
            0.52 * scale,
            0.38,
            2,
        )
        (status_width, _), _ = cv2.getTextSize(
            status, cv2.FONT_HERSHEY_SIMPLEX, status_scale, 2
        )
        source_text = source_label[:34]
        source_text, source_scale = self._fit_text(
            source_text,
            max(80, panel_width - 190),
            0.38 * scale,
            0.22,
            1,
        )
        (source_width, _), _ = cv2.getTextSize(
            source_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            source_scale,
            1,
        )
        source_type_text = self.source_type.upper()
        source_type_text, source_type_scale = self._fit_text(
            source_type_text,
            max(40, panel_width // 8),
            0.30 * scale,
            0.22,
            1,
        )
        timestamp_text, timestamp_scale = self._fit_text(
            timestamp,
            max(100, panel_width // 3),
            0.38 * scale,
            0.22,
            1,
        )
        header = [
            (title, (panel_x + padding, panel_y + max(18, int(header_height * 0.42))), (245, 248, 252), 1, title_scale),
            (status, (panel_x + panel_width - status_width - padding, panel_y + max(18, int(header_height * 0.42))), status_color, 2, status_scale),
            (source_text, (panel_x + padding, panel_y + header_height - 8), (170, 190, 210), 1, source_scale),
            (source_type_text, (panel_x + padding + source_width + 8, panel_y + header_height - 8), (170, 190, 210), 1, source_type_scale),
            (timestamp_text, (panel_x + panel_width - min(panel_width // 3, 170) - padding, panel_y + header_height - 8), (210, 220, 232), 1, timestamp_scale),
        ]

        available_width = max(1, panel_width - 2 * padding)
        card_width = max(1, available_width // column_count)
        metric_layout: list[dict[str, Any]] = []
        abbreviations = {
            "CURRENT OCCUPANCY": "OCCUPANCY",
            "SESSION ENTRIES": "ENTRIES",
            "SESSION EXITS": "EXITS",
            "ACTIVE PERSONS": "ACTIVE",
            "PROCESSING FPS": "PROCESS FPS",
        }
        for index, (label, value, detail) in enumerate(metrics):
            row = index // column_count
            column = index % column_count
            x = panel_x + padding + column * card_width
            y = panel_y + header_height + row * row_height
            cell_width = card_width - padding
            display_label = label
            if not self._text_fits(label, cell_width, label_scale, 1):
                display_label = abbreviations.get(label, label)
            display_label, fitted_label_scale = self._fit_text(
                display_label,
                cell_width,
                label_scale,
                0.22,
                1,
            )
            display_value, fitted_value_scale = self._fit_text(
                value,
                cell_width,
                value_scale,
                0.38,
                2,
            )
            display_detail, fitted_detail_scale = self._fit_text(
                detail,
                cell_width,
                detail_scale,
                0.22,
                1,
            )
            label_baseline = y + max(12, int(row_height * 0.22))
            value_baseline = y + max(29, int(row_height * 0.50))
            detail_baseline = y + max(44, int(row_height * 0.78))
            metric_layout.append({
                "label": display_label,
                "value": display_value,
                "detail": display_detail,
                "label_pos": (x, min(label_baseline, panel_y + panel_height - 2)),
                "value_pos": (x, min(value_baseline, panel_y + panel_height - 2)),
                "detail_pos": (x, min(detail_baseline, panel_y + panel_height - 2)),
                "label_scale": fitted_label_scale,
                "value_scale": fitted_value_scale,
                "detail_scale": fitted_detail_scale,
                "rect": (x, y, x + card_width, y + row_height),
            })

        return {
            "panel": (panel_x, panel_y, panel_width, panel_height),
            "column_count": column_count,
            "row_count": row_count,
            "fonts": {
                "header": header_scale,
                "label": label_scale,
                "value": value_scale,
                "detail": detail_scale,
            },
            "header": header,
            "metrics": metric_layout,
        }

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
        height, width = annotated.shape[:2]

        # Drawing order: counting line, detections, track IDs, then statistics.
        cv2.line(annotated, self.point_a, self.point_b, (0, 220, 255), 3)
        cv2.circle(annotated, self.point_a, 6, (0, 220, 0), -1)
        cv2.circle(annotated, self.point_b, 6, (0, 0, 255), -1)
        for track in track_list:
            x1, y1, x2, y2 = (int(value) for value in track.box)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
            foot_x = (x1 + x2) // 2
            foot_y = y2
            cv2.circle(annotated, (foot_x, foot_y), 4, (0, 255, 255), -1)
            label = f"ID {track.track_id}  {track.confidence:.2f}"
            cv2.putText(annotated, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        active_ids = ", ".join(str(track.track_id) for track in track_list[:8])
        metrics = [
            ("CURRENT OCCUPANCY", str(occupancy), ""),
            ("SESSION ENTRIES", str(session_entries), f"Lifetime {entries}"),
            ("SESSION EXITS", str(session_exits), f"Lifetime {exits}"),
            ("ACTIVE PERSONS", str(len(track_list)), f"IDs {active_ids or '-'}"),
            ("PROCESSING FPS", f"{processing_fps:.1f}", f"Inference {inference_fps:.1f}"),
        ]
        layout = self._calculate_overlay_layout(
            width,
            height,
            self.source_label,
            timestamp,
            metrics,
        )
        panel_x, panel_y, panel_width, panel_height = layout["panel"]
        original_roi = annotated[
            panel_y:panel_y + panel_height,
            panel_x:panel_x + panel_width,
        ].copy()
        panel_roi = np.full(
            (panel_height, panel_width, 3),
            (20, 29, 42),
            dtype=np.uint8,
        )
        cv2.addWeighted(
            original_roi,
            0.18,
            panel_roi,
            0.82,
            0,
            original_roi,
        )
        annotated[
            panel_y:panel_y + panel_height,
            panel_x:panel_x + panel_width,
        ] = original_roi

        header_items = layout["header"]
        for text, position, color, thickness, font_scale in header_items:
            cv2.putText(
                annotated,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        for item in layout["metrics"]:
            label, value, detail = item["label"], item["value"], item["detail"]
            cv2.putText(
                annotated,
                label,
                item["label_pos"],
                cv2.FONT_HERSHEY_SIMPLEX,
                item["label_scale"],
                (150, 174, 196),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                value,
                item["value_pos"],
                cv2.FONT_HERSHEY_SIMPLEX,
                item["value_scale"],
                (245, 248, 252),
                2 if item["value_scale"] >= 0.45 else 1,
                cv2.LINE_AA,
            )
            if detail:
                cv2.putText(
                    annotated,
                    detail,
                    item["detail_pos"],
                    cv2.FONT_HERSHEY_SIMPLEX,
                    item["detail_scale"],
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
                if self.source_type == "video":
                    self._output_queue.put(frame.copy())
                else:
                    self._output_queue.put(frame.copy(), timeout=0.05)
            except queue.Full:
                if self.writer_error is None:
                    self.writer_error = (
                        "Output writer queue remained full; recording cannot keep up."
                    )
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
            wait_ms = 1
            if self.playback_source_fps > 0:
                now = time.perf_counter()
                if self._playback_next_time is None:
                    self._playback_next_time = now + (1.0 / self.playback_source_fps)
                    wait_ms = 1
                else:
                    remaining = self._playback_next_time - now
                    if remaining > 0:
                        wait_ms = max(1, int(math.ceil(remaining * 1000.0)))
                        actual_wait_start = time.perf_counter()
                        key_pressed = cv2.waitKey(wait_ms) & 0xFF
                        actual_wait = time.perf_counter() - actual_wait_start
                        while (
                            self._playback_next_time is not None
                            and self._playback_next_time <= time.perf_counter()
                        ):
                            self._playback_next_time += 1.0 / self.playback_source_fps
                        key_processed = key_pressed
                        try:
                            window_visible = cv2.getWindowProperty(
                                "People Counting",
                                cv2.WND_PROP_VISIBLE,
                            )
                        except cv2.error:
                            window_visible = 0
                        return key_processed in (ord("q"), ord("Q"), 27) or window_visible < 1
                    while (
                        self._playback_next_time is not None
                        and self._playback_next_time <= now
                    ):
                        self._playback_next_time += 1.0 / self.playback_source_fps
                    wait_ms = 1
            key_pressed = cv2.waitKey(wait_ms) & 0xFF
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
