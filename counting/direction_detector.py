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
        towards_side: str | None = None,
        away_side: str | None = None,
    ):
        self.point_a = tuple(float(value) for value in point_a)
        self.point_b = tuple(float(value) for value in point_b)
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.dead_zone = max(0.0, float(dead_zone))
        self.track_sides: dict[int, int] = {}
        self.track_points: dict[int, tuple[float, float]] = {}
        self.candidates: dict[int, dict[str, Any]] = {}
        self.track_distances: dict[int, float] = {}
        self.track_history: dict[int, list[tuple[float, float]]] = {}
        self.last_crossing: dict[int, dict[str, Any]] = {}
        self.towards_side = str(towards_side).lower() if towards_side else None
        self.away_side = str(away_side).lower() if away_side else None

    def signed_distance(self, point: tuple[float, float]) -> float:
        px, py = point
        ax, ay = self.point_a
        bx, by = self.point_b
        dx = bx - ax
        dy = by - ay
        length = (dx * dx + dy * dy) ** 0.5
        if length <= 1e-9:
            return 0.0
        return ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length

    def side_of_signed_distance(self, point: tuple[float, float]) -> int:
        distance = self.signed_distance(point)
        if abs(distance) <= self.dead_zone:
            return 0
        return 1 if distance > 0 else -1

    def _point_on_segment(self, point: tuple[float, float], tolerance: float = 1.0) -> bool:
        px, py = point
        ax, ay = self.point_a
        bx, by = self.point_b
        min_x = min(ax, bx) - tolerance
        max_x = max(ax, bx) + tolerance
        min_y = min(ay, by) - tolerance
        max_y = max(ay, by) + tolerance
        if not (min_x <= px <= max_x and min_y <= py <= max_y):
            return False
        dx = bx - ax
        dy = by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-9:
            return False
        projection = ((px - ax) * dx + (py - ay) * dy) / length_sq
        return -0.02 <= projection <= 1.02

    def _trajectory_intersects_segment(
        self,
        previous: tuple[float, float],
        current: tuple[float, float],
    ) -> bool:
        ax, ay = previous
        bx, by = current
        cx, cy = self.point_a
        dx, dy = self.point_b

        def cross(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> float:
            return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)

        ab_c = cross(ax, ay, bx, by, cx, cy)
        ab_d = cross(ax, ay, bx, by, dx, dy)
        cd_a = cross(cx, cy, dx, dy, ax, ay)
        cd_b = cross(cx, cy, dx, dy, bx, by)
        return (
            ab_c * ab_d <= 1e-9
            and cd_a * cd_b <= 1e-9
        )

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
        history = self.track_history.setdefault(track_id, [])
        history.append(tuple(float(value) for value in point))
        if len(history) > 3:
            del history[:-3]
        point = tuple(float(value) for value in point)

        side = self.side_of_signed_distance(point)
        distance = self.signed_distance(point)
        self.track_distances[track_id] = distance
        if side == 0:
            self.track_points[track_id] = point
            self.candidates.pop(track_id, None)
            return None

        previous_side = self.track_sides.get(track_id)
        previous_point = self.track_points.get(track_id, point)
        self.track_points[track_id] = point
        if previous_side is None:
            self.track_sides[track_id] = side
            return None

        candidate = self.candidates.get(track_id)
        if candidate is not None:
            if side == int(candidate["to_side"]):
                candidate["count"] = int(candidate["count"]) + 1
                if candidate["count"] >= self.confirmation_frames:
                    result = self._confirm_crossing(
                        track_id,
                        int(candidate["from_side"]),
                        side,
                        str(candidate["direction"]),
                    )
                    del self.candidates[track_id]
                    return result
                return None
            if side == int(candidate["from_side"]):
                del self.candidates[track_id]
                self.track_sides[track_id] = side
                return None
            del self.candidates[track_id]

        if side != previous_side:
            direction = "a_to_b" if previous_side < 0 and side > 0 else "b_to_a"
            intersects = self._trajectory_intersects_segment(previous_point, point)
            if not intersects:
                self.track_sides[track_id] = side
                self.last_crossing[track_id] = {
                    "status": "rejected",
                    "reason": "finite-line segment",
                    "previous_side": previous_side,
                    "current_side": side,
                }
                return None
            self.candidates[track_id] = {
                "from_side": previous_side,
                "to_side": side,
                "direction": direction,
                "count": 1,
            }
            if self.confirmation_frames <= 1:
                result = self._confirm_crossing(track_id, previous_side, side, direction)
                del self.candidates[track_id]
                return result
            return None
        else:
            self.track_sides[track_id] = side
        return None

    def _confirm_crossing(
        self,
        track_id: int,
        from_side: int,
        to_side: int,
        direction: str,
    ) -> str:
        from_label = "b" if from_side > 0 else "a"
        to_label = "b" if to_side > 0 else "a"
        result = direction
        if (
            self.towards_side
            and self.away_side
            and from_label == self.away_side
            and to_label == self.towards_side
        ):
            result = "entry"
        elif (
            self.towards_side
            and self.away_side
            and from_label == self.towards_side
            and to_label == self.away_side
        ):
            result = "exit"

        self.track_sides[track_id] = to_side
        self.last_crossing[track_id] = {
            "status": "confirmed",
            "previous_side": from_side,
            "current_side": to_side,
            "direction": result,
        }
        return result

    def remove_track(self, track_id: int) -> None:
        self.track_sides.pop(track_id, None)
        self.track_points.pop(track_id, None)
        self.candidates.pop(track_id, None)
        self.track_distances.pop(track_id, None)
        self.track_history.pop(track_id, None)
        self.last_crossing.pop(track_id, None)

    def reset(self) -> None:
        self.track_sides.clear()
        self.track_points.clear()
        self.candidates.clear()
        self.track_distances.clear()
        self.track_history.clear()
        self.last_crossing.clear()
