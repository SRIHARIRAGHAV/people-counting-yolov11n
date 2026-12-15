import io
import unittest
from unittest import mock

import main
from utils.terminal_output import (
    build_dashboard_lines,
    fallback_decision,
)


class TestDashboardView(unittest.TestCase):
    def _state(self, active_count=0):
        return {
            "source_name": "park_video",
            "source_type": "VIDEO",
            "status": "PROCESSING",
            "width": 1038,
            "height": 480,
            "source_fps": 30.0,
            "processing_fps": 9.4,
            "total_unique_people": 98,
            "total_entries": 3,
            "total_exits": 1,
            "current_occupancy": 2,
            "active_ids": list(range(1, active_count + 1)),
            "captured_frames": 388,
            "processed_frames": 384,
            "total_frames": 476,
            "recording": True,
            "recent_events": [],
        }

    def test_line_width_is_exactly_72(self):
        lines = build_dashboard_lines(self._state(5))
        self.assertTrue(lines)
        self.assertEqual({len(line) for line in lines}, {72})

    def test_height_is_constant(self):
        for count in (0, 1, 5, 12):
            self.assertEqual(len(build_dashboard_lines(self._state(count))), 50)

    def test_live_status_maps_real_state(self):
        with mock.patch("main.terminal_output.render") as render:
            main._print_live_status(
                source_name="video_15",
                source_type="video",
                status="PROCESSING",
                width=1920,
                height=1080,
                source_fps=10.0,
                captured_frames=50,
                processed_frames=50,
                total_frames=100,
                elapsed_seconds=5.0,
                starting_occupancy=0,
                current_occupancy=0,
                session_entries=1,
                session_exits=1,
                active_tracks=2,
                active_ids=[101, 205],
                lifetime_entries=1,
                lifetime_exits=1,
                fps_snapshot={"processing_fps": 12.5},
                recording=False,
                output_path="outputs/video.mp4",
                total_unique_people=11,
            )
        state = render.call_args.args[0]
        self.assertEqual(state["active_ids"], [101, 205])
        self.assertEqual(state["total_unique_people"], 11)
        self.assertEqual(state["total_entries"], 1)

    def test_live_status_passes_daily_counts_and_reporting_date(self):
        with mock.patch("main.terminal_output.render") as render:
            main._print_live_status(
                source_name="camera",
                source_type="usb",
                status="LIVE",
                width=640,
                height=480,
                source_fps=30.0,
                captured_frames=20,
                processed_frames=20,
                total_frames=0,
                elapsed_seconds=1.0,
                starting_occupancy=5,
                current_occupancy=5,
                session_entries=20,
                session_exits=15,
                active_tracks=3,
                active_ids=[1, 2, 3],
                lifetime_entries=200,
                lifetime_exits=195,
                fps_snapshot={},
                recording=False,
                output_path="",
                daily_summary={
                    "today_entries": 20,
                    "today_exits": 15,
                    "reporting_date": "2026-12-15",
                    "reset_time": "00:00",
                    "timezone": "Asia/Kolkata",
                },
            )
        state = render.call_args.args[0]
        self.assertEqual(state["today_entries"], 20)
        self.assertEqual(state["today_exits"], 15)
        self.assertEqual(state["reporting_date"], "15-12-2026")
        self.assertEqual(state["reset_time"], "12:00 AM")
        self.assertEqual(state["current_occupancy"], 5)

    def test_live_status_refresh_is_callable_multiple_times_before_shutdown(self):
        with mock.patch("main.terminal_output.render") as render:
            for processed in (10, 25, 40):
                main._print_live_status(
                    source_name="video_15",
                    source_type="video",
                    status="PROCESSING",
                    width=1920,
                    height=1080,
                    source_fps=10.0,
                    captured_frames=processed,
                    processed_frames=processed,
                    total_frames=100,
                    elapsed_seconds=processed / 10.0,
                    starting_occupancy=0,
                    current_occupancy=0,
                    session_entries=0,
                    session_exits=0,
                    active_tracks=0,
                    active_ids=[],
                    lifetime_entries=0,
                    lifetime_exits=0,
                    fps_snapshot={"processing_fps": 10.0},
                    recording=False,
                    output_path="outputs/video.mp4",
                    total_unique_people=0,
                )
        self.assertEqual(render.call_count, 3)
        states = [call.args[0] for call in render.call_args_list]
        self.assertTrue(all(state["status"] == "PROCESSING" for state in states))
        self.assertEqual([state["processed_frames"] for state in states], [10, 25, 40])

    def test_no_active_tracks_displays_zero_and_none_message(self):
        lines = build_dashboard_lines(self._state(0))
        text = "\n".join(lines)
        self.assertIn("Active Persons", text)
        self.assertIn("0", text)
        self.assertIn("No active persons", text)

    def test_long_track_list_keeps_fixed_rows(self):
        lines = build_dashboard_lines(self._state(12))
        text = "\n".join(lines)
        self.assertIn("+8 more", text)
        active_rows = [
            line for line in lines
            if line[1:16].strip().isdigit() and "ACTIVE" in line
        ]
        self.assertEqual(len(active_rows), 4)

    def test_fallback_decision(self):
        allowed, reason = fallback_decision(False, 120, 60)
        self.assertFalse(allowed)
        self.assertIn("not a TTY", reason)
        allowed, reason = fallback_decision(True, 73, 60)
        self.assertFalse(allowed)
        self.assertIn("Terminal too small", reason)
        self.assertTrue(fallback_decision(True, 74, 50)[0])


if __name__ == "__main__":
    unittest.main()
