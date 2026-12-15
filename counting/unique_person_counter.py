"""Cumulative unique-person counting for valid ByteTrack identities."""

from __future__ import annotations

from typing import Iterable


class UniquePersonCounter:
    """Count each tracked-person lifecycle once during a counting session."""

    def __init__(self, track_buffer: int = 30):
        self.track_buffer = max(1, int(track_buffer))
        self._counted_track_ids: set[int] = set()
        self._active_track_ids: set[int] = set()
        self._missing_frames: dict[int, int] = {}
        self._unique_count = 0

    @property
    def counted_track_ids(self) -> set[int]:
        return set(self._counted_track_ids)

    @property
    def unique_count(self) -> int:
        return self._unique_count

    def get_unique_count(self) -> int:
        return self._unique_count

    def get_cumulative_count(self) -> int:
        return self._unique_count

    def get_count(self) -> int:
        return self._unique_count

    @property
    def cumulative_count(self) -> int:
        return self._unique_count

    def update(self, valid_track_ids: Iterable[int]) -> int:
        valid_ids: set[int] = set()
        for track_id in valid_track_ids:
            try:
                track_id_int = int(track_id)
            except (TypeError, ValueError):
                continue
            if track_id_int >= 0:
                valid_ids.add(track_id_int)

        for track_id in valid_ids:
            if track_id not in self._counted_track_ids:
                self._counted_track_ids.add(track_id)
                self._unique_count += 1
            self._missing_frames.pop(track_id, None)

        newly_missing = self._active_track_ids - valid_ids
        for track_id in newly_missing:
            self._missing_frames[track_id] = 1

        for track_id in tuple(self._missing_frames):
            if track_id not in newly_missing and track_id not in valid_ids:
                self._missing_frames[track_id] += 1

        for track_id, missing_frames in tuple(self._missing_frames.items()):
            if missing_frames >= self.track_buffer:
                # ByteTrack has exceeded its configured identity buffer.  The
                # same numeric ID may now denote a different track lifecycle.
                self._counted_track_ids.discard(track_id)
                del self._missing_frames[track_id]

        self._active_track_ids = valid_ids
        return self._unique_count

    def process_tracks(self, tracks: Iterable[object]) -> int:
        valid_ids = [
            getattr(track, "track_id", getattr(track, "id", -1))
            for track in tracks
        ]
        return self.update(valid_ids)

    def update_track_ids(self, valid_track_ids: Iterable[int]) -> int:
        return self.update(valid_track_ids)

    def reset_session(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._counted_track_ids.clear()
        self._active_track_ids.clear()
        self._missing_frames.clear()
        self._unique_count = 0
