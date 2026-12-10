import unittest
import tempfile
from pathlib import Path

from counting.line_counter import LineCounter
from counting.direction_detector import DirectionDetector
from counting.duplicate_prevention import DuplicatePrevention
from tracking.bytetrack_manager import Track
from counting.occupancy_manager import OccupancyManager


CONFIG = {
    "counting": {
        "line": {"point_a": [0, 100], "point_b": [200, 100]},
        "entry_direction": "a_to_b",
        "exit_direction": "b_to_a",
        "crossing_confirmation_frames": 1,
        "duplicate_cooldown_seconds": 0.0,
        "lost_track_frames": 30,
    }
}


class TestCounting(unittest.TestCase):
    def test_person_approaching_line_and_turning_back_is_not_counted(self):
        config = {
            **CONFIG,
            "counting": {
                **CONFIG["counting"],
                "crossing_confirmation_frames": 2,
            },
        }
        counter = LineCounter(config)
        counter.process_tracks([Track(91, (40, 40, 60, 96), 0.9)])
        counter.process_tracks([Track(91, (40, 98, 60, 138), 0.9)])
        events = counter.process_tracks([Track(91, (40, 40, 60, 96), 0.9)])
        self.assertEqual(events, [])
        self.assertEqual(counter.total_entries, 0)
        self.assertEqual(counter.total_exits, 0)

    def test_person_standing_on_dead_zone_is_not_counted(self):
        config = {
            **CONFIG,
            "counting": {
                **CONFIG["counting"],
                "dead_zone": 5,
                "crossing_confirmation_frames": 1,
            },
        }
        counter = LineCounter(config)
        counter.process_tracks([Track(92, (40, 92, 60, 104), 0.9)])
        for _ in range(5):
            events = counter.process_tracks([Track(92, (40, 92, 60, 104), 0.9)])
        self.assertEqual(events, [])
        self.assertEqual(counter.total_entries, 0)

    def test_track_id_lost_longer_than_lost_track_frames_resets_crossing_state(self):
        config = {
            **CONFIG,
            "counting": {
                **CONFIG["counting"],
                "lost_track_frames": 2,
                "crossing_confirmation_frames": 1,
            },
        }
        counter = LineCounter(config)
        counter.process_tracks([Track(93, (40, 40, 60, 80), 0.9)])
        counter.process_tracks([])
        counter.process_tracks([])
        counter.process_tracks([Track(93, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 0)

    def test_entry_crossing(self):
        counter = LineCounter(CONFIG)
        events = counter.process_tracks([Track(1, (40, 40, 60, 80), 0.9)])
        events = counter.process_tracks([Track(1, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 1)
        self.assertEqual(counter.session_entries, 1)
        self.assertEqual(counter.session_exits, 0)
        self.assertEqual(counter.current_occupancy, 1)
        self.assertEqual(events[0]["event_type"], "ENTRY")

    def test_exit_crossing(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([Track(2, (40, 120, 60, 160), 0.9)])
        counter.process_tracks([Track(2, (40, 40, 60, 80), 0.9)])
        self.assertEqual(counter.total_exits, 1)

    def test_repeated_crossing_prevention(self):
        prevention = DuplicatePrevention(cooldown_seconds=3.0)
        now = 100.0
        self.assertTrue(prevention.allow_crossing(3, "entry", now))
        self.assertFalse(prevention.allow_crossing(3, "entry", now + 1.0))

    def test_occupancy_is_entries_minus_exits_without_negative_value(self):
        counter = LineCounter(CONFIG)
        counter.total_entries = 2
        counter.total_exits = 5
        self.assertEqual(counter.current_occupancy, 0)

    def test_multiple_people_cross_simultaneously(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([
            Track(11, (40, 40, 60, 80), 0.9),
            Track(12, (80, 40, 100, 80), 0.9),
        ])
        events = counter.process_tracks([
            Track(11, (40, 120, 60, 160), 0.9),
            Track(12, (80, 120, 100, 160), 0.9),
        ])
        self.assertEqual(len(events), 2)
        self.assertEqual(counter.total_entries, 2)

    def test_five_people_cross_simultaneously(self):
        counter = LineCounter(CONFIG)
        initial = [
            Track(track_id, (track_id * 20, 40, track_id * 20 + 20, 80), 0.9)
            for track_id in range(1, 6)
        ]
        counter.process_tracks(initial)
        crossing = [
            Track(track_id, (track_id * 20, 120, track_id * 20 + 20, 160), 0.9)
            for track_id in range(1, 6)
        ]
        events = counter.process_tracks(crossing)
        self.assertEqual(len(events), 5)
        self.assertEqual(counter.total_entries, 5)

    def test_two_people_cross_in_opposite_directions(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([
            Track(21, (40, 40, 60, 80), 0.9),
            Track(22, (80, 120, 100, 160), 0.9),
        ])
        events = counter.process_tracks([
            Track(21, (40, 120, 60, 160), 0.9),
            Track(22, (80, 40, 100, 80), 0.9),
        ])
        self.assertEqual([event["event_type"] for event in events].count("ENTRY"), 1)
        self.assertEqual([event["event_type"] for event in events].count("EXIT"), 1)

    def test_enter_exit_and_reenter_for_one_person(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([Track(31, (40, 40, 60, 80), 0.9)])
        counter.process_tracks([Track(31, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 1)
        counter.process_tracks([Track(31, (40, 40, 60, 80), 0.9)])
        self.assertEqual(counter.total_exits, 1)
        counter.process_tracks([Track(31, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 2)
        self.assertEqual(counter.current_occupancy, 1)

    def test_track_id_reuse_is_not_blocked(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([Track(41, (40, 40, 60, 80), 0.9)])
        counter.process_tracks([Track(41, (40, 120, 60, 160), 0.9)])
        counter.release_track(41)
        counter.process_tracks([Track(41, (80, 40, 100, 80), 0.9)])
        counter.process_tracks([Track(41, (80, 120, 100, 160), 0.9)])
        self.assertEqual(counter.total_entries, 2)

    def test_temporary_occlusion_preserves_track_side(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([Track(51, (40, 40, 60, 80), 0.9)])
        counter.process_tracks([])
        counter.process_tracks([Track(51, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 1)

    def test_multiple_people_cross_with_three_second_cooldown(self):
        counter = LineCounter({
            **CONFIG,
            "counting": {**CONFIG["counting"], "duplicate_cooldown_seconds": 3.0},
        })
        counter.process_tracks([
            Track(61, (40, 40, 60, 80), 0.9),
            Track(62, (80, 40, 100, 80), 0.9),
        ])
        events = counter.process_tracks([
            Track(61, (40, 120, 60, 160), 0.9),
            Track(62, (80, 120, 100, 160), 0.9),
        ])
        self.assertEqual(len(events), 2)

    def test_negative_occupancy_is_clamped_by_default(self):
        counter = LineCounter(CONFIG)
        counter.total_entries = 1
        counter.total_exits = 3
        self.assertEqual(counter.current_occupancy, 0)

    def test_negative_occupancy_can_be_explicitly_enabled(self):
        config = {
            **CONFIG,
            "counting": {**CONFIG["counting"], "allow_negative_occupancy": True},
        }
        counter = LineCounter(config)
        counter.total_entries = 1
        counter.total_exits = 3
        self.assertEqual(counter.current_occupancy, -2)

    def test_person_standing_near_line_does_not_repeat_event(self):
        counter = LineCounter(CONFIG)
        counter.process_tracks([Track(71, (40, 40, 60, 80), 0.9)])
        counter.process_tracks([Track(71, (40, 120, 60, 160), 0.9)])
        for _ in range(5):
            counter.process_tracks([Track(71, (40, 120, 60, 160), 0.9)])
        self.assertEqual(counter.total_entries, 1)

    def test_occupancy_persists_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "test_camera",
                    "initial_occupancy": 10,
                    "persistence_path": "occupancy.db",
                }
            }
            first = LineCounter(config, root)
            first.process_tracks([Track(81, (40, 40, 60, 80), 0.9)])
            first.process_tracks([Track(81, (40, 120, 60, 160), 0.9)])
            first.occupancy.close()

            restarted = LineCounter(config, root)
            self.assertEqual(restarted.initial_occupancy, 10)
            self.assertEqual(restarted.total_entries, 1)
            self.assertEqual(restarted.current_occupancy, 11)
            restarted.occupancy.close()


if __name__ == "__main__":
    unittest.main()
