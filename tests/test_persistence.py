import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from counting.occupancy_manager import OccupancyManager


class TestPersistentOccupancy(unittest.TestCase):
    def test_entry_and_exit_event_fields_are_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = OccupancyManager(
                Path(tmp),
                initial_occupancy=5,
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            entry = manager.process_event(101, "entry")
            exit_event = manager.process_event(101, "exit")

            self.assertIsNotNone(entry)
            self.assertIsNotNone(exit_event)
            self.assertEqual(entry["camera_id"], "camera-a")
            self.assertEqual(entry["track_id"], 101)
            self.assertEqual(entry["event_type"], "ENTRY")
            self.assertIn("timestamp", entry)
            event_time = datetime.fromisoformat(entry["timestamp"])
            self.assertEqual(
                entry["reporting_date"],
                manager._reporting_date_for(event_time).isoformat(),
            )
            self.assertEqual(entry["occupancy"], 6)
            self.assertEqual(exit_event["occupancy"], 5)

            events = manager.events()
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["occupancy"], 5)
            self.assertTrue(events[0]["event_id"])
            manager.close()

    def test_duplicate_event_id_and_dedup_key_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = OccupancyManager(
                Path(tmp),
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            first = manager.process_event(
                201,
                "entry",
                event_id="fixed-event-id",
                dedup_key="crossing-201-1",
            )
            duplicate_id = manager.process_event(
                201,
                "entry",
                event_id="fixed-event-id",
                dedup_key="crossing-201-2",
            )
            duplicate_dedup = manager.process_event(
                202,
                "entry",
                event_id="other-event-id",
                dedup_key="crossing-201-1",
            )

            self.assertIsNotNone(first)
            self.assertIsNone(duplicate_id)
            self.assertIsNone(duplicate_dedup)
            initial, entries, exits = manager.load()
            self.assertEqual((initial, entries, exits), (0, 1, 0))
            manager.close()

    def test_occupancy_and_events_restore_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = OccupancyManager(
                root,
                initial_occupancy=10,
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            first.process_event(301, "entry")
            first.process_event(302, "exit")
            first.close()

            restarted = OccupancyManager(
                root,
                initial_occupancy=0,
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            initial, entries, exits = restarted.load()
            self.assertEqual(initial, 10)
            self.assertEqual(entries, 1)
            self.assertEqual(exits, 1)
            self.assertEqual(restarted.camera_state()["current_occupancy"], 10)
            self.assertEqual(len(restarted.events()), 2)
            restarted.close()

    def test_multi_camera_state_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camera_a = OccupancyManager(
                root,
                initial_occupancy=2,
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            camera_b = OccupancyManager(
                root,
                initial_occupancy=7,
                persistence_path="occupancy.db",
                camera_id="camera-b",
            )
            camera_a.process_event(401, "entry")
            camera_b.process_event(501, "exit")

            states = camera_a.all_camera_states()
            by_camera = {state["camera_id"]: state for state in states}
            self.assertEqual(by_camera["camera-a"]["current_occupancy"], 3)
            self.assertEqual(by_camera["camera-b"]["current_occupancy"], 6)
            camera_a.close()
            camera_b.close()

    def test_existing_database_is_migrated_with_dedup_column_and_indexes(self):
        with tempfile.TemporaryDirectory() as tmp:
            database_path = Path(tmp) / "occupancy.db"
            connection = sqlite3.connect(str(database_path))
            connection.execute(
                """
                CREATE TABLE occupancy_state (
                    camera_id TEXT PRIMARY KEY,
                    initial_occupancy INTEGER NOT NULL,
                    total_entries INTEGER NOT NULL,
                    total_exits INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE occupancy_events (
                    event_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    occupancy INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO occupancy_events(
                    event_id, camera_id, track_id, event_type, timestamp, occupancy
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "legacy-entry",
                    "camera-a",
                    9,
                    "ENTRY",
                    "2026-12-15T18:29:00+00:00",
                    1,
                ),
            )
            connection.commit()
            connection.close()

            manager = OccupancyManager(
                Path(tmp),
                persistence_path="occupancy.db",
                camera_id="camera-a",
            )
            columns = {
                row[1]
                for row in manager._conn.execute(
                    "PRAGMA table_info(occupancy_events)"
                )
            }
            indexes = {
                row[1]
                for row in manager._conn.execute(
                    "PRAGMA index_list(occupancy_events)"
                )
            }
            self.assertIn("dedup_key", columns)
            self.assertIn("reporting_date", columns)
            self.assertIn("uq_occupancy_event_dedup", indexes)
            self.assertEqual(manager.counts_for_date("2026-12-15"), (1, 0))
            manager.close()


if __name__ == "__main__":
    unittest.main()
