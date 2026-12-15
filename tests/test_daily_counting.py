import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfoNotFoundError

from counting.line_counter import LineCounter
from counting.occupancy_manager import OccupancyManager, _resolve_timezone
from tracking.bytetrack_manager import Track


class TestDailyCounting(unittest.TestCase):
    def test_entries_exits_and_historical_dates_use_kolkata_calendar(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [datetime(2026, 12, 15, 18, 29, tzinfo=timezone.utc)]
            manager = OccupancyManager(
                Path(tmp),
                persistence_path="occupancy.db",
                camera_id="camera-a",
                clock=lambda: now[0],
            )

            manager.process_event(1, "entry")
            now[0] = datetime(2026, 12, 15, 18, 31, tzinfo=timezone.utc)
            manager.process_event(2, "exit")

            self.assertEqual(manager.counts_for_date("2026-12-15"), (1, 0))
            self.assertEqual(manager.counts_for_date("2026-12-16"), (0, 1))
            self.assertEqual(manager.daily_summary()["reporting_date"], "2026-12-16")
            self.assertEqual(manager.daily_summary()["today_exits"], 1)
            self.assertEqual(
                [event["reporting_date"] for event in manager.events()][::-1],
                ["2026-12-15", "2026-12-16"],
            )
            manager.close()

    def test_daily_counts_transition_at_midnight_without_changing_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [datetime(2026, 12, 15, 18, 29, 59, tzinfo=timezone.utc)]
            config = {
                "counting": {
                    "line": {"point_a": [0, 100], "point_b": [200, 100]},
                    "entry_direction": "a_to_b",
                    "exit_direction": "b_to_a",
                    "crossing_confirmation_frames": 1,
                    "duplicate_cooldown_seconds": 0.0,
                    "persistence_path": "occupancy.db",
                    "daily_reset": {
                        "enabled": True,
                        "timezone": "Asia/Kolkata",
                        "reset_time": "00:00",
                    },
                }
            }
            counter = LineCounter(config, Path(tmp), clock=lambda: now[0])

            counter.process_tracks([Track(1, (40, 40, 60, 80), 0.9)])
            counter.process_tracks([Track(1, (40, 120, 60, 160), 0.9)])
            self.assertEqual(counter.daily_summary["today_entries"], 1)
            self.assertEqual(counter.current_occupancy, 1)

            now[0] = datetime(2026, 12, 15, 18, 30, tzinfo=timezone.utc)
            self.assertEqual(counter.daily_summary["reporting_date"], "2026-12-16")
            self.assertEqual(counter.daily_summary["today_entries"], 0)
            self.assertEqual(counter.current_occupancy, 1)

            counter.process_tracks([Track(2, (80, 40, 100, 80), 0.9)])
            counter.process_tracks([Track(2, (80, 120, 100, 160), 0.9)])
            self.assertEqual(counter.daily_summary["today_entries"], 1)
            self.assertEqual(counter.current_occupancy, 2)
            counter.close()

    def test_restart_after_midnight_preserves_history_and_lifetime_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = [datetime(2026, 12, 15, 18, 29, tzinfo=timezone.utc)]
            first = OccupancyManager(
                root,
                persistence_path="occupancy.db",
                camera_id="camera-a",
                clock=lambda: now[0],
            )
            first.process_event(1, "entry")
            first.close()

            now[0] = datetime(2026, 12, 15, 18, 30, tzinfo=timezone.utc)
            restarted = OccupancyManager(
                root,
                persistence_path="occupancy.db",
                camera_id="camera-a",
                clock=lambda: now[0],
            )
            self.assertEqual(restarted.daily_summary()["today_entries"], 0)
            self.assertEqual(restarted.load(), (0, 1, 0))
            self.assertEqual(restarted.camera_state()["current_occupancy"], 1)
            self.assertEqual(restarted.counts_for_date("2026-12-15"), (1, 0))

            restarted.process_event(2, "entry")
            self.assertEqual(restarted.daily_summary()["today_entries"], 1)
            self.assertEqual(restarted.camera_state()["current_occupancy"], 2)
            restarted.close()

    def test_kolkata_timezone_is_available_without_windows_timezone_database(self):
        with mock.patch(
            "counting.occupancy_manager.ZoneInfo",
            side_effect=ZoneInfoNotFoundError("missing system zoneinfo"),
        ):
            reporting_timezone = _resolve_timezone("Asia/Kolkata")

        midnight_utc = datetime(2026, 12, 15, 18, 30, tzinfo=timezone.utc)
        self.assertEqual(
            midnight_utc.astimezone(reporting_timezone).isoformat(),
            "2026-12-16T00:00:00+05:30",
        )

    def test_missing_non_kolkata_timezone_data_is_reported(self):
        with mock.patch(
            "counting.occupancy_manager.ZoneInfo",
            side_effect=ZoneInfoNotFoundError("missing system zoneinfo"),
        ):
            with self.assertRaisesRegex(ValueError, "Timezone data is unavailable"):
                _resolve_timezone("Europe/London")


if __name__ == "__main__":
    unittest.main()
