"""Direction detection for actual virtual-line crossings."""

from __future__ import annotations

from typing import Any, Optional


class DirectionDetector:
    """Track each person's side history and confirm side changes."""

    def __init__(
        self,
        point_a: tuple[float, float],
        point_b: tuple[float, float],
        confirmation_frames: int = 2,
        dead_zone: float = 0.0,
    ):
        self.point_a = tuple(float(value) for value in point_a)
        self.point_b = tuple(float(value) for value in point_b)
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.dead_zone = max(0.0, float(dead_zone))
        self.track_sides: dict[int, int] = {}
        self.track_points: dict[int, tuple[float, float]] = {}
        self.candidates: dict[int, dict[str, Any]] = {}

    def side_of_line(self, point: tuple[float, float]) -> int:
        px, py = point
        ax, ay = self.point_a
        bx, by = self.point_b
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        line_length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        distance = abs(cross) / line_length if line_length > 0 else abs(cross)
        if distance <= self.dead_zone:
            return 0
        tolerance = 1e-6
        if cross > tolerance:
            return 1
        if cross < -tolerance:
            return -1
        return 0

    def update(
        self,
        track_id: int,
        point: tuple[float, float],
        timestamp: Optional[str] = None,
    ) -> Optional[str]:
        side = self.side_of_line(point)
        if side == 0:
            self.track_points[track_id] = point
            self.candidates.pop(track_id, None)
            return None

        previous_side = self.track_sides.get(track_id)
        self.track_points[track_id] = point
        if previous_side is None:
            self.track_sides[track_id] = side
            return None

        candidate = self.candidates.get(track_id)
        if candidate is not None:
            if side == int(candidate["to_side"]):
                candidate["count"] = int(candidate["count"]) + 1
                if candidate["count"] >= self.confirmation_frames:
                    self.track_sides[track_id] = side
                    direction = str(candidate["direction"])
                    del self.candidates[track_id]
                    return direction
                return None
            if side == int(candidate["from_side"]):
                del self.candidates[track_id]
                self.track_sides[track_id] = side
                return None
            del self.candidates[track_id]

        if side != previous_side:
            direction = "a_to_b" if previous_side < 0 and side > 0 else "b_to_a"
            self.candidates[track_id] = {
                "from_side": previous_side,
                "to_side": side,
                "direction": direction,
                "count": 1,
            }
            if self.confirmation_frames <= 1:
                self.track_sides[track_id] = side
                del self.candidates[track_id]
                return direction
        else:
            self.track_sides[track_id] = side
        return None

    def remove_track(self, track_id: int) -> None:
        self.track_sides.pop(track_id, None)
        self.track_points.pop(track_id, None)
        self.candidates.pop(track_id, None)

    def reset(self) -> None:
        self.track_sides.clear()
        self.track_points.clear()
        self.candidates.clear()
