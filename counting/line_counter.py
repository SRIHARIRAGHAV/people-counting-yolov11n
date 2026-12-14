"""Validated line-crossing entry and exit counter."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .direction_detector import DirectionDetector
from .duplicate_prevention import DuplicatePrevention
from .occupancy_manager import OccupancyManager


class LineCounter:
    """Process individual tracks and generate validated counting events."""

    @staticmethod
    def scale_line_for_frame(
        point_a: tuple[float, float],
        point_b: tuple[float, float],
        frame_width: int,
        frame_height: int,
        reference_width: float = 640.0,
        reference_height: float = 720.0,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        frame_width = max(1, int(frame_width))
        frame_height = max(1, int(frame_height))
        reference_width = max(1.0, float(reference_width))
        reference_height = max(1.0, float(reference_height))
        scale_x = frame_width / reference_width
        scale_y = frame_height / reference_height
        scaled_a = (
            min(max(0.0, point_a[0] * scale_x), float(frame_width - 1)),
            min(max(0.0, point_a[1] * scale_y), float(frame_height - 1)),
        )
        scaled_b = (
            min(max(0.0, point_b[0] * scale_x), float(frame_width - 1)),
            min(max(0.0, point_b[1] * scale_y), float(frame_height - 1)),
        )
        return scaled_a, scaled_b

    def __init__(self, config: dict[str, Any], project_root: Path | str | None = None):
        counting = config.get("counting", {})
        line = counting.get("line", {})
        point_a = tuple(float(value) for value in line.get("point_a", [320, 360]))
        point_b = tuple(float(value) for value in line.get("point_b", [320, 720]))
        if point_a == point_b:
            raise ValueError("Counting line point_a and point_b must be different.")
        self.point_a = point_a
        self.point_b = point_b
        self.entry_direction = str(counting.get("entry_direction", "a_to_b")).lower()
        self.exit_direction = str(counting.get("exit_direction", "b_to_a")).lower()
        if self.entry_direction not in {"a_to_b", "b_to_a"}:
            raise ValueError("entry_direction must be 'a_to_b' or 'b_to_a'.")
        if self.exit_direction not in {"a_to_b", "b_to_a"}:
            raise ValueError("exit_direction must be 'a_to_b' or 'b_to_a'.")
        if self.entry_direction == self.exit_direction:
            raise ValueError("entry_direction and exit_direction must be different.")
        confirmation = max(1, int(counting.get("crossing_confirmation_frames", 2)))
        cooldown = 0.0
        self.lost_track_frames = max(1, int(counting.get("lost_track_frames", 30)))
        self.dead_zone = max(0.0, float(counting.get("dead_zone", 0.0)))
        self.duplicate_prevention_enabled = bool(
            counting.get("duplicate_prevention_enabled", True)
        )
        self.allow_negative_occupancy = bool(
            counting.get("allow_negative_occupancy", False)
        )
        self.session_only = bool(counting.get("session_only", False))
        self.debug_crossings = bool(counting.get("debug_crossings", False))
        towards_side = counting.get("towards_camera_side")
        away_side = counting.get("away_camera_side")
        self.direction = DirectionDetector(
            point_a,
            point_b,
            confirmation,
            self.dead_zone,
            towards_side=towards_side,
            away_side=away_side,
        )
        self.duplicate_prevention = DuplicatePrevention(cooldown)
        project_root = project_root or getattr(self, "project_root", None)
        persistence_path = counting.get("persistence_path") or ":memory:"
        if project_root is None:
            project_root = Path.cwd()
        self.occupancy = OccupancyManager(
            project_root,
            counting.get("initial_occupancy", 0),
            persistence_path,
            counting.get("camera_id", "camera_01"),
            self.allow_negative_occupancy,
        )
        initial, entries, exits = self.occupancy.load()
        self.initial_occupancy = initial
        if self.session_only:
            self.initial_occupancy = 0
            self._total_entries = 0
            self._total_exits = 0
        else:
            self._total_entries = entries
            self._total_exits = exits
        self._session_entries = 0
        self._session_exits = 0
        self.events = self.occupancy.events()
        self._active_track_ids: set[int] = set()
        self._missing_frames: dict[int, int] = {}

    @property
    def current_occupancy(self) -> int:
        if self.session_only:
            occupancy = self._session_entries - self._session_exits
            return occupancy if self.allow_negative_occupancy else max(0, occupancy)
        occupancy = self.initial_occupancy + self._total_entries - self._total_exits
        return occupancy if self.allow_negative_occupancy else max(0, occupancy)

    @property
    def total_entries(self) -> int:
        return self._total_entries

    @total_entries.setter
    def total_entries(self, value: int) -> None:
        self._total_entries = int(value)

    @property
    def total_exits(self) -> int:
        return self._total_exits

    @total_exits.setter
    def total_exits(self, value: int) -> None:
        self._total_exits = int(value)

    @property
    def session_entries(self) -> int:
        return self._session_entries

    @property
    def session_exits(self) -> int:
        return self._session_exits

    def process_tracks(self, tracks: Iterable[Any]) -> list[dict[str, Any]]:
        track_list = list(tracks)
        active_ids = set()
        new_events: list[dict[str, Any]] = []

        for track in track_list:
            track_id = int(getattr(track, "track_id", getattr(track, "id", -1)))
            box = getattr(track, "box", None)
            if track_id < 0 or box is None:
                continue
            active_ids.add(track_id)
            self._missing_frames.pop(track_id, None)
            x1, y1, x2, y2 = (float(value) for value in box)
            reference_point = ((x1 + x2) / 2.0, y2)
            crossing_direction = self.direction.update(track_id, reference_point)
            if crossing_direction is None:
                continue

            event_type: Optional[str] = None
            if crossing_direction in {"entry", "ENTRY"}:
                event_type = "entry"
            elif crossing_direction in {"exit", "EXIT"}:
                event_type = "exit"
            elif crossing_direction == self.entry_direction:
                event_type = "entry"
            elif crossing_direction == self.exit_direction:
                event_type = "exit"
            if event_type is None:
                continue
            if (
                self.duplicate_prevention_enabled
                and not self.duplicate_prevention.allow_crossing(track_id, event_type)
            ):
                continue
            persistent_event = self.occupancy.process_event(track_id, event_type)
            if persistent_event is None:
                continue
            initial, entries, exits = self.occupancy.load()
            if self.session_only:
                self.initial_occupancy = 0
                self._total_entries = 0
                self._total_exits = 0
            else:
                self.initial_occupancy = initial
                self._total_entries = entries
                self._total_exits = exits
            event = dict(persistent_event)
            event["tracking_id"] = track_id
            event["track_id"] = track_id
            event["direction"] = crossing_direction
            event["event_type"] = event_type.upper()
            if self.debug_crossings:
                debug = self.direction.last_crossing.get(track_id, {})
                event["debug"] = {
                    "track_id": track_id,
                    "previous_side": debug.get("previous_side"),
                    "current_side": debug.get("current_side"),
                    "direction": crossing_direction,
                    "crossing": "CONFIRMED",
                    "counted": "YES",
                }
            self.events.insert(0, event)
            if event_type == "entry":
                self._session_entries += 1
            else:
                self._session_exits += 1
            new_events.append(event)

        newly_missing = self._active_track_ids - active_ids
        for track_id in tuple(self._missing_frames):
            if track_id not in active_ids:
                if track_id not in newly_missing:
                    self._missing_frames[track_id] = self._missing_frames.get(track_id, 0) + 1
        for track_id in newly_missing:
            self._missing_frames[track_id] = 1
        for track_id in tuple(active_ids):
            self._missing_frames.pop(track_id, None)
        for track_id in tuple(self._missing_frames):
            if self._missing_frames[track_id] >= self.lost_track_frames:
                self.direction.remove_track(track_id)
                self.duplicate_prevention.mark_missing(track_id)
                del self._missing_frames[track_id]
                self.duplicate_prevention.prune_missing(
                    lost_track_seconds=0.0
                )

        self._active_track_ids = active_ids
        self.duplicate_prevention.mark_seen(active_ids)
        return new_events

    def reset(self) -> None:
        self.occupancy.reset(self.initial_occupancy)
        _, entries, exits = self.occupancy.load()
        if self.session_only:
            self.initial_occupancy = 0
            self._total_entries = 0
            self._total_exits = 0
        else:
            self._total_entries = entries
            self._total_exits = exits
        self.events.clear()
        self._session_entries = 0
        self._session_exits = 0
        self._active_track_ids.clear()
        self._missing_frames.clear()
        self.direction.reset()
        self.duplicate_prevention.reset()

    def release_track(self, track_id: int) -> None:
        """Release counting state when a tracker confirms that an ID is reused or expired."""
        self.direction.remove_track(int(track_id))
        self.duplicate_prevention.release_track(int(track_id))
        self._missing_frames.pop(int(track_id), None)
        self._active_track_ids.discard(int(track_id))

    def close(self) -> None:
        self.occupancy.close()
