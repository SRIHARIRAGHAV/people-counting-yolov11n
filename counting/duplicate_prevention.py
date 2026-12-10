"""Duplicate-crossing event validation."""

from __future__ import annotations

import time
from typing import Iterable


class DuplicatePrevention:
    """Prevent repeated events while allowing genuine re-entry after cooldown."""

    def __init__(self, cooldown_seconds: float = 3.0):
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._counted_at: dict[int, dict[str, float]] = {}
        self._missing_since: dict[int, float] = {}

    def is_duplicate(self, track_id: int, event_type: str, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        event_type = event_type.lower()
        record = self._counted_at.get(track_id, {})
        latest_event = record.get("__latest_event__")
        last = record.get(event_type)
        if (
            latest_event == event_type
            and last is not None
            and current - float(last) < self.cooldown_seconds
        ):
            return True
        return False

    def mark_counted(self, track_id: int, event_type: str, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        record = self._counted_at.setdefault(track_id, {})
        event_type = event_type.lower()
        record[event_type] = current
        record["__latest_event__"] = event_type

    def mark_seen(self, active_track_ids: Iterable[int]) -> None:
        active = set(active_track_ids)
        for track_id in tuple(self._missing_since):
            if track_id in active:
                del self._missing_since[track_id]

    def mark_missing(self, track_id: int, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        self._missing_since.setdefault(track_id, current)

    def prune_missing(self, lost_track_seconds: float = 1.0, now: float | None = None) -> list[int]:
        current = time.monotonic() if now is None else float(now)
        released: list[int] = []
        for track_id, missing_since in list(self._missing_since.items()):
            if current - missing_since >= lost_track_seconds:
                released.append(track_id)
                del self._missing_since[track_id]
                self._counted_at.pop(track_id, None)
        return released

    def allow_crossing(self, track_id: int, event_type: str, now: float | None = None) -> bool:
        if self.is_duplicate(track_id, event_type, now):
            return False
        self.mark_counted(track_id, event_type, now)
        return True

    def reset(self) -> None:
        self._counted_at.clear()
        self._missing_since.clear()

    def release_track(self, track_id: int) -> None:
        self._counted_at.pop(int(track_id), None)
        self._missing_since.pop(int(track_id), None)
