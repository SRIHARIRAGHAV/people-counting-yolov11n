"""Ultralytics ByteTrack integration and tracking result container."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    confidence: float
    hit_count: int = 1


class ByteTrackManager:
    """Maintain ByteTrack state around Ultralytics tracking or supplied detections."""

    def __init__(self, config: dict[str, Any], detector: Optional[Any] = None):
        tracking = config.get("tracking", {})
        self.detector = detector
        self.track_buffer = int(tracking.get("track_buffer", 30))
        self.track_high_thresh = float(tracking.get("track_high_thresh", 0.25))
        self.track_low_thresh = float(tracking.get("track_low_thresh", 0.10))
        self.match_thresh = float(tracking.get("match_thresh", 0.8))
        self.new_track_thresh = float(tracking.get("new_track_thresh", 0.25))
        self.conf_thresh = float(tracking.get("conf_thresh", 0.35))
        self.iou_thresh = float(tracking.get("iou_thresh", 0.45))
        self.min_track_hits = max(1, int(tracking.get("min_track_hits", 1)))
        if str(tracking.get("tracker", "bytetrack")).lower() != "bytetrack":
            raise ValueError("Only the Ultralytics ByteTrack tracker is supported.")
        project_root = getattr(detector, "project_root", None)
        self.tracker_config = (
            project_root.joinpath("configs", "bytetrack.yaml")
            if project_root is not None
            else "configs/bytetrack.yaml"
        )
        self._last_tracks: dict[int, Track] = {}
        self._track_hits: dict[int, int] = {}
        self.last_tracking_error: Optional[str] = None
        self.last_inference_ms = 0.0
        self.last_tracking_ms = 0.0

    @staticmethod
    def active_track_ids(tracks: Iterable[Track]) -> list[int]:
        """Return sorted, unique IDs for the current confirmed tracker output."""
        active_ids: set[int] = set()
        for track in tracks:
            track_id = int(getattr(track, "track_id", getattr(track, "id", -1)))
            if track_id >= 0:
                active_ids.add(track_id)
        return sorted(active_ids)

    def get_active_tracks(self) -> list[Track]:
        """Return the latest successful tracker update with no duplicate IDs."""
        return [
            track
            for track_id, track in sorted(self._last_tracks.items())
        ]

    def get_active_track_ids(self) -> list[int]:
        return self.active_track_ids(self.get_active_tracks())

    def update(self, frame: np.ndarray, detections: Optional[Iterable[Any]] = None) -> list[Track]:
        if frame is None:
            return []

        model = getattr(self.detector, "model", None)
        if bool(getattr(self.detector, "tiled_inference_enabled", False)):
            try:
                call_start = time.perf_counter()
                tile_detections = getattr(self.detector, "detect_tiles", lambda _frame: [])(frame)
                tracks = self.update_tiled_with_bytetrack(frame, tile_detections)
                wall_ms = (time.perf_counter() - call_start) * 1000.0
                self.last_inference_ms = wall_ms
                self.last_tracking_ms = 0.0
                self._last_tracks = {
                    track.track_id: track
                    for track in tracks
                    if int(track.track_id) >= 0
                }
                return tracks
            except Exception as exc:
                self.last_tracking_error = str(exc)

        if model is not None and hasattr(model, "track"):
            try:
                call_start = time.perf_counter()
                track_kwargs = {
                    "persist": True,
                    "tracker": str(self.tracker_config),
                    "conf": self.conf_thresh,
                    "iou": self.iou_thresh,
                    "imgsz": getattr(self.detector, "image_size", 640),
                    "device": getattr(self.detector, "device", "cpu"),
                    "classes": [0],
                    "max_det": getattr(self.detector, "max_detections", 300),
                    "verbose": False,
                }
                if bool(getattr(self.detector, "fp16", False)):
                    track_kwargs["half"] = True
                results = model.track(frame, **track_kwargs)
                wall_ms = (time.perf_counter() - call_start) * 1000.0
                inference_ms = 0.0
                for result in results:
                    speed = getattr(result, "speed", None)
                    if isinstance(speed, dict):
                        inference_ms = max(inference_ms, float(speed.get("inference", 0.0)))
                self.last_inference_ms = inference_ms
                self.last_tracking_ms = max(0.0, wall_ms - inference_ms)
                tracks = self._parse_ultralytics(results, getattr(frame, "shape", None))
                self._last_tracks = {
                    track.track_id: track
                    for track in tracks
                    if int(track.track_id) >= 0
                }
                return tracks
            except Exception as exc:
                self.last_tracking_error = str(exc)

        if detections is None:
            detections = getattr(self.detector, "detect", lambda _frame: [])(frame)
        tracks = self.update_tracks(detections)
        self._last_tracks = {
            track.track_id: track
            for track in tracks
            if int(track.track_id) >= 0
        }
        return tracks

    def _parse_ultralytics(
        self,
        results: Iterable[Any],
        frame_shape: tuple[int, ...] | Any | None = None,
    ) -> list[Track]:
        tracks: list[Track] = []
        seen_track_ids: set[int] = set()
        emitted_track_ids: set[int] = set()
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            ids = getattr(boxes, "id", None)
            if ids is None:
                continue
            for box, track_id, score, cls in zip(
                boxes.xyxy.detach().cpu().numpy(),
                ids.detach().cpu().numpy(),
                boxes.conf.detach().cpu().numpy(),
                boxes.cls.detach().cpu().numpy(),
            ):
                if int(cls) != 0:
                    continue
                confidence = float(score)
                if confidence < self.conf_thresh:
                    continue
                box_tuple = tuple(float(value) for value in box)
                track_id_int = int(track_id)
                seen_track_ids.add(track_id_int)
                filter_method = getattr(self.detector, "_passes_geometric_filter", None)
                if filter_method is not None and not filter_method(box_tuple, frame_shape):
                    continue
                hit_count = self._track_hits.get(track_id_int, 0) + 1
                self._track_hits[track_id_int] = hit_count
                if hit_count < self.min_track_hits:
                    continue
                if track_id_int not in emitted_track_ids:
                    tracks.append(
                        Track(track_id_int, box_tuple, confidence, hit_count)
                    )
                    emitted_track_ids.add(track_id_int)
        for track_id in tuple(self._track_hits):
            if track_id not in seen_track_ids:
                del self._track_hits[track_id]
        return tracks

    def update_tiled_with_bytetrack(
        self,
        frame: np.ndarray,
        detections: Iterable[Any],
    ) -> list[Track]:
        """Run Ultralytics BYTETracker over detections merged from tiled inference."""
        if not hasattr(self, "_byte_tracker"):
            from types import SimpleNamespace

            args = SimpleNamespace(
                track_high_thresh=self.track_high_thresh,
                track_low_thresh=self.track_low_thresh,
                track_buffer=self.track_buffer,
                match_thresh=self.match_thresh,
                new_track_thresh=self.new_track_thresh,
                fuse_score=True,
            )
            from ultralytics.trackers.byte_tracker import BYTETracker

            self._byte_tracker = BYTETracker(args)

        detection_list = list(detections)
        if not detection_list:
            try:
                tracked_output = self._byte_tracker.update(
                    self._empty_boxes(frame),
                    frame,
                )
            except Exception:
                tracked_output = np.empty((0, 8), dtype=np.float32)
        else:
            import torch
            from ultralytics.engine.results import Boxes

            raw = np.asarray(
                [
                    [
                        detection.box[0],
                        detection.box[1],
                        detection.box[2],
                        detection.box[3],
                        detection.confidence,
                        detection.class_id,
                    ]
                    for detection in detection_list
                ],
                dtype=np.float32,
            )
            boxes = Boxes(torch.from_numpy(raw), frame.shape[:2])
            tracked_output = self._byte_tracker.update(boxes, frame)

        tracks: list[Track] = []
        seen_track_ids: set[int] = set()
        emitted_track_ids: set[int] = set()
        for row in np.asarray(tracked_output):
            if len(row) < 7:
                continue
            x1, y1, x2, y2 = (float(value) for value in row[:4])
            track_id_int = int(row[4])
            confidence = float(row[5])
            class_id = int(row[6])
            if class_id != 0 or confidence < self.conf_thresh:
                continue
            seen_track_ids.add(track_id_int)
            hit_count = self._track_hits.get(track_id_int, 0) + 1
            self._track_hits[track_id_int] = hit_count
            if hit_count < self.min_track_hits:
                continue
            if track_id_int not in emitted_track_ids:
                tracks.append(
                    Track(track_id_int, (x1, y1, x2, y2), confidence, hit_count)
                )
                emitted_track_ids.add(track_id_int)
        for track_id in tuple(self._track_hits):
            if track_id not in seen_track_ids:
                del self._track_hits[track_id]
        self._last_tracks = {
            track.track_id: track
            for track in tracks
            if int(track.track_id) >= 0
        }
        return tracks

    @staticmethod
    def _empty_boxes(frame: np.ndarray) -> Any:
        import torch
        from ultralytics.engine.results import Boxes

        raw = np.empty((0, 6), dtype=np.float32)
        return Boxes(torch.from_numpy(raw), frame.shape[:2])

    def update_tracks(self, detections: Iterable[Any]) -> list[Track]:
        """Update from externally supplied track/detection objects for testing or integrations."""
        tracks: list[Track] = []
        seen_track_ids: set[int] = set()
        emitted_track_ids: set[int] = set()
        for index, item in enumerate(detections):
            track_id = getattr(item, "track_id", getattr(item, "id", index + 1))
            box = getattr(item, "box", None)
            confidence = float(getattr(item, "confidence", 0.0))
            if box is not None:
                track_id_int = int(track_id)
                seen_track_ids.add(track_id_int)
                hit_count = getattr(item, "hit_count", None)
                if hit_count is None:
                    hit_count = self._track_hits.get(track_id_int, 0) + 1
                    self._track_hits[track_id_int] = hit_count
                else:
                    hit_count = int(hit_count)
                    self._track_hits[track_id_int] = hit_count
                if hit_count < self.min_track_hits:
                    continue
                if track_id_int not in emitted_track_ids:
                    tracks.append(
                        Track(track_id_int, tuple(float(v) for v in box), confidence, hit_count)
                    )
                    emitted_track_ids.add(track_id_int)
        for track_id in tuple(self._track_hits):
            if track_id not in seen_track_ids:
                del self._track_hits[track_id]
        self._last_tracks = {track.track_id: track for track in tracks}
        return tracks
