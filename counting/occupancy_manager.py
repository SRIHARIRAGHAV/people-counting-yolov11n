"""Persistent occupancy state and validated counting events."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterable


class OccupancyManager:
    def __init__(
        self,
        project_root: Path,
        initial_occupancy: int = 0,
        persistence_path: str | Path = "outputs/occupancy.db",
        camera_id: str = "camera_01",
        allow_negative: bool = False,
    ):
        self.project_root = Path(project_root)
        self.camera_id = str(camera_id)
        self.allow_negative = bool(allow_negative)
        self.initial_occupancy = max(0, int(initial_occupancy))
        path = Path(persistence_path)
        if str(persistence_path) == ":memory:":
            self.persistence_path = Path(":memory:")
            database_path = ":memory:"
        else:
            self.persistence_path = path if path.is_absolute() else self.project_root / path
            self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
            database_path = str(self.persistence_path)
        self._lock = Lock()
        self._conn = sqlite3.connect(database_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize_database()

    def _initialize_database(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS occupancy_state (
                    camera_id TEXT PRIMARY KEY,
                    initial_occupancy INTEGER NOT NULL,
                    total_entries INTEGER NOT NULL,
                    total_exits INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS occupancy_events (
                    event_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    occupancy INTEGER NOT NULL,
                    dedup_key TEXT
                )
                """
            )
            event_columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(occupancy_events)")
            }
            if "dedup_key" not in event_columns:
                self._conn.execute(
                    "ALTER TABLE occupancy_events ADD COLUMN dedup_key TEXT"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_occupancy_events_camera_timestamp "
                "ON occupancy_events(camera_id, timestamp DESC)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_occupancy_events_camera_track "
                "ON occupancy_events(camera_id, track_id)"
            )
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_occupancy_event_dedup "
                "ON occupancy_events(camera_id, dedup_key) "
                "WHERE dedup_key IS NOT NULL"
            )
            row = self._conn.execute(
                "SELECT * FROM occupancy_state WHERE camera_id = ?", (self.camera_id,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO occupancy_state(camera_id, initial_occupancy, total_entries, total_exits) VALUES (?, ?, 0, 0)",
                    (self.camera_id, self.initial_occupancy),
                )

    def load(self) -> tuple[int, int, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT initial_occupancy, total_entries, total_exits FROM occupancy_state WHERE camera_id = ?",
                (self.camera_id,),
            ).fetchone()
        if row is None:
            return self.initial_occupancy, 0, 0
        return int(row["initial_occupancy"]), int(row["total_entries"]), int(row["total_exits"])

    def _current(self, initial: int, entries: int, exits: int) -> int:
        value = initial + entries - exits
        return value if self.allow_negative else max(0, value)

    def process_event(
        self,
        track_id: int,
        event_type: str,
        event_id: str | None = None,
        dedup_key: str | None = None,
    ) -> dict[str, Any] | None:
        event_type = event_type.lower()
        if event_type not in {"entry", "exit"}:
            return None
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT initial_occupancy, total_entries, total_exits FROM occupancy_state WHERE camera_id = ?",
                (self.camera_id,),
            ).fetchone()
            if row is None:
                return None
            initial = int(row["initial_occupancy"])
            entries = int(row["total_entries"])
            exits = int(row["total_exits"])
            if event_id is None:
                event_id = str(uuid.uuid4())
            if dedup_key is not None:
                dedup_key = str(dedup_key)
            event = {
                "event_id": event_id,
                "camera_id": self.camera_id,
                "track_id": int(track_id),
                "event_type": event_type.upper(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if dedup_key is not None:
                existing = self._conn.execute(
                    "SELECT event_id FROM occupancy_events "
                    "WHERE camera_id = ? AND dedup_key = ?",
                    (self.camera_id, dedup_key),
                ).fetchone()
                if existing is not None:
                    return None

            duplicate = self._conn.execute(
                "SELECT event_id FROM occupancy_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if duplicate is not None:
                return None

            next_entries = entries + (1 if event_type == "entry" else 0)
            next_exits = exits + (1 if event_type == "exit" else 0)
            occupancy = self._current(initial, next_entries, next_exits)
            event["occupancy"] = occupancy
            inserted = self._conn.execute(
                """
                INSERT OR IGNORE INTO occupancy_events(
                    event_id, camera_id, track_id, event_type, timestamp, occupancy, dedup_key
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["camera_id"],
                    event["track_id"],
                    event["event_type"],
                    event["timestamp"],
                    event["occupancy"],
                    dedup_key,
                ),
            )
            if inserted.rowcount != 1:
                return None
            self._conn.execute(
                "UPDATE occupancy_state SET total_entries = ?, total_exits = ? WHERE camera_id = ?",
                (next_entries, next_exits, self.camera_id),
            )
        return event

    def events(self, limit: int = 1000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, camera_id, track_id, event_type, timestamp, occupancy "
                "FROM occupancy_events WHERE camera_id = ? ORDER BY timestamp DESC LIMIT ?",
                (self.camera_id, max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def camera_state(self) -> dict[str, Any]:
        initial, entries, exits = self.load()
        return {
            "camera_id": self.camera_id,
            "initial_occupancy": initial,
            "total_entries": entries,
            "total_exits": exits,
            "current_occupancy": self._current(initial, entries, exits),
        }

    def all_camera_states(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT camera_id, initial_occupancy, total_entries, total_exits "
                "FROM occupancy_state ORDER BY camera_id"
            ).fetchall()
        return [
            {
                "camera_id": row["camera_id"],
                "initial_occupancy": int(row["initial_occupancy"]),
                "total_entries": int(row["total_entries"]),
                "total_exits": int(row["total_exits"]),
                "current_occupancy": self._current(
                    int(row["initial_occupancy"]),
                    int(row["total_entries"]),
                    int(row["total_exits"]),
                ),
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self, initial_occupancy: int = 0) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE occupancy_state SET initial_occupancy = ?, total_entries = 0, total_exits = 0 WHERE camera_id = ?",
                (max(0, int(initial_occupancy)), self.camera_id),
            )
            self._conn.execute(
                "DELETE FROM occupancy_events WHERE camera_id = ?", (self.camera_id,)
            )
