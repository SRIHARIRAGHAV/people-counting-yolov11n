import unittest
import tempfile
from pathlib import Path

from counting.line_counter import LineCounter
from counting.direction_detector import DirectionDetector
from counting.duplicate_prevention import DuplicatePrevention
from tracking.bytetrack_manager import Track
from counting.occupancy_manager import OccupancyManager
from utils.config_loader import ConfigLoader
from main import entrance_config_key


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

    def test_video_session_is_zero_and_not_persistent_across_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "video_session",
                    "session_only": True,
                    "initial_occupancy": 0,
                    "persistence_path": ":memory:",
                }
            }

            video_a = LineCounter(base, root)
            video_a.process_tracks([Track(101, (40, 40, 60, 80), 0.9)])
            video_a.process_tracks([Track(101, (40, 120, 60, 160), 0.9)])
            self.assertEqual(video_a.current_occupancy, 1)
            self.assertEqual(video_a.session_entries, 1)
            self.assertEqual(video_a.total_entries, 0)
            video_a.occupancy.close()

            video_b = LineCounter(base, root)
            self.assertEqual(video_b.current_occupancy, 0)
            self.assertEqual(video_b.session_entries, 0)
            self.assertEqual(video_b.session_exits, 0)
            self.assertEqual(video_b.total_entries, 0)
            self.assertEqual(video_b.total_exits, 0)
            video_b.occupancy.close()

    def test_usb_and_rtsp_camera_occupancy_is_isolated_and_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usb_0 = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "usb_0",
                    "persistence_path": "occupancy.db",
                }
            }
            usb_1 = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "usb_1",
                    "persistence_path": "occupancy.db",
                }
            }
            rtsp_1 = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "rtsp_camera_1",
                    "persistence_path": "occupancy.db",
                }
            }
            rtsp_2 = {
                "counting": {
                    **CONFIG["counting"],
                    "camera_id": "rtsp_camera_2",
                    "persistence_path": "occupancy.db",
                }
            }

            camera = LineCounter(usb_0, root)
            camera.process_tracks([Track(201, (40, 40, 60, 80), 0.9)])
            camera.process_tracks([Track(201, (40, 120, 60, 160), 0.9)])
            camera.occupancy.close()

            other_usb = LineCounter(usb_1, root)
            self.assertEqual(other_usb.current_occupancy, 0)
            other_usb.occupancy.close()

            rtsp_a = LineCounter(rtsp_1, root)
            rtsp_a.process_tracks([Track(301, (40, 40, 60, 80), 0.9)])
            rtsp_a.process_tracks([Track(301, (40, 120, 60, 160), 0.9)])
            rtsp_a.occupancy.close()

            rtsp_b = LineCounter(rtsp_2, root)
            self.assertEqual(rtsp_b.current_occupancy, 0)
            rtsp_b.occupancy.close()

            rtsp_restarted = LineCounter(rtsp_1, root)
            self.assertEqual(rtsp_restarted.current_occupancy, 1)
            self.assertEqual(rtsp_restarted.session_entries, 0)
            self.assertEqual(rtsp_restarted.session_exits, 0)
            rtsp_restarted.occupancy.close()

    def test_recorded_video_line_scales_to_actual_frame_and_counts_once(self):
        frame_width, frame_height = 1038, 480
        line_a, line_b = LineCounter.scale_line_for_frame(
            (320.0, 360.0),
            (320.0, 720.0),
            frame_width,
            frame_height,
            640.0,
            720.0,
        )
        self.assertGreaterEqual(line_a[0], 0)
        self.assertLess(line_a[0], frame_width)
        self.assertLessEqual(line_b[1], frame_height - 1)

        config = {
            "counting": {
                **CONFIG["counting"],
                "camera_id": "video_session",
                "session_only": True,
                "persistence_path": ":memory:",
                "line": {
                    "point_a": list(line_a),
                    "point_b": list(line_b),
                },
                "entry_direction": "b_to_a",
                "exit_direction": "a_to_b",
                "crossing_confirmation_frames": 1,
            }
        }
        counter = LineCounter(config)
        events = []
        events += counter.process_tracks([
            Track(501, (line_a[0] - 60, 180, line_a[0] - 20, 300), 0.9)
        ])
        events += counter.process_tracks([
            Track(501, (line_a[0] + 20, 180, line_a[0] + 60, 300), 0.9)
        ])
        repeated = counter.process_tracks([
            Track(501, (line_a[0] + 40, 180, line_a[0] + 80, 300), 0.9)
        ])
        events += repeated

        self.assertEqual(counter.session_entries, 1)
        self.assertEqual(counter.session_exits, 0)
        self.assertEqual(counter.current_occupancy, 1)
        self.assertEqual(repeated, [])

        exit_events = counter.process_tracks([
            Track(501, (line_a[0] - 60, 180, line_a[0] - 20, 300), 0.9)
        ])
        exit_events += counter.process_tracks([
            Track(501, (line_a[0] - 80, 180, line_a[0] - 40, 300), 0.9)
        ])
        self.assertEqual(counter.session_exits, 1)
        self.assertEqual(counter.current_occupancy, 0)
        counter.occupancy.close()

    def test_saved_entrance_geometry_loads_for_repeated_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = ConfigLoader(Path(tmp))
            entrance = {
                "reference_width": 1920,
                "reference_height": 1080,
                "line": {
                    "point_a": [960, 500],
                    "point_b": [960, 900],
                },
                "entry_direction": "a_to_b",
                "exit_direction": "b_to_a",
            }
            loader.save_entrance("usb_0", entrance)
            loaded = loader.load_entrance("usb_0")
            self.assertEqual(loaded, entrance)
            self.assertIsNone(loader.load_entrance("usb_1"))

    def test_entrance_keys_are_separate_for_video_and_cameras(self):
        self.assertEqual(
            entrance_config_key("video", "video/park_video.mp4", "video_session"),
            "video_park_video",
        )
        self.assertEqual(
            entrance_config_key("usb", "0", "usb_0"),
            "usb_0",
        )
        self.assertEqual(
            entrance_config_key("rtsp", "rtsp://camera", "rtsp_camera_1"),
            "rtsp_camera_1",
        )


if __name__ == "__main__":
    unittest.main()
