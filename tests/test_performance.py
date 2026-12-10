import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from performance.fps_monitor import FPSMonitor
from tracking.bytetrack_manager import Track
from video import video_display
from video.video_display import VideoDisplay


class TestPerformance(unittest.TestCase):
    def test_fps_monitor_records_latency_and_resources(self):
        monitor = FPSMonitor()
        monitor.configure_resource_monitoring(0.1)
        monitor.record_inference(0.012)
        monitor.record_tracking(0.003)
        monitor.record_processing(0.020)
        monitor.record_counting(0.001)
        monitor.sample_resources()

        snapshot = monitor.snapshot()
        self.assertIn("average_inference_latency_ms", snapshot)
        self.assertIn("cpu_percent", snapshot)
        self.assertIn("memory_rss_mib", snapshot)
        self.assertGreaterEqual(snapshot["average_inference_latency_ms"], 12.0)

    def test_disabled_rendering_skips_overlays(self):
        display = VideoDisplay(
            {
                "video": {
                    "display_enabled": False,
                    "output_enabled": False,
                },
                "counting": {},
            }
        )
        self.assertFalse(display.needs_rendering())

    def test_async_writer_uses_bounded_queue_and_source_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "benchmark.mp4"
            display = VideoDisplay(
                {
                    "video": {
                        "display_enabled": False,
                        "output_enabled": True,
                        "output_async": True,
                        "output_queue_size": 2,
                        "output_path": str(output_path),
                        "output_codec": "mp4v",
                        "output_fps": 30.0,
                    },
                    "counting": {"camera_id": "camera-a"},
                }
            )
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            display.initialize_writer(frame, fps=12.0)
            for _ in range(4):
                annotated = display.draw(
                    frame,
                    [Track(7, (10, 20, 80, 160), 0.9)],
                    5,
                    2,
                    3,
                    12.0,
                    10.0,
                    "cpu",
                    1,
                    0,
                )
                display.show(annotated)
            display.release()

            self.assertTrue(display.output_async)
            self.assertEqual(display.output_queue_size, 2)
            self.assertTrue(display.recording_complete, display.writer_error)
            output = Path(display.output_path)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)

            import cv2

            capture = cv2.VideoCapture(str(output))
            self.assertTrue(capture.isOpened())
            decoded = 0
            while True:
                ok, decoded_frame = capture.read()
                if not ok:
                    break
                decoded += 1
                self.assertEqual(decoded_frame.shape, (480, 640, 3))
            self.assertEqual(decoded, 4)
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 12.0, delta=0.1)
            capture.release()

    def test_counting_line_selection_supports_confirmation_and_redraw(self):
        display = VideoDisplay({"video": {}, "counting": {}})
        callback = None
        callback_state = None
        key_calls = 0
        cv2 = video_display.cv2

        def set_mouse_callback(_window, handler, state):
            nonlocal callback, callback_state
            callback = handler
            callback_state = state
            handler(cv2.EVENT_LBUTTONDOWN, 10, 20, 0, state)
            handler(cv2.EVENT_MOUSEMOVE, 40, 50, 0, state)
            handler(cv2.EVENT_LBUTTONUP, 40, 50, 0, state)

        def wait_key(_delay):
            nonlocal key_calls
            key_calls += 1
            if key_calls == 1:
                return ord("R")
            callback(cv2.EVENT_LBUTTONDOWN, 100, 120, 0, callback_state)
            callback(cv2.EVENT_MOUSEMOVE, 150, 170, 0, callback_state)
            callback(cv2.EVENT_LBUTTONUP, 150, 170, 0, callback_state)
            return 13

        with (
            mock.patch.object(cv2, "namedWindow"),
            mock.patch.object(cv2, "setMouseCallback", side_effect=set_mouse_callback),
            mock.patch.object(cv2, "imshow"),
            mock.patch.object(cv2, "waitKey", side_effect=wait_key),
            mock.patch.object(cv2, "getWindowProperty", return_value=1),
            mock.patch.object(cv2, "destroyWindow"),
        ):
            selected = display.select_counting_line(
                np.zeros((200, 300, 3), dtype=np.uint8)
            )

        self.assertEqual(selected, ((100, 120), (150, 170)))
        self.assertEqual(display.point_a, (100, 120))
        self.assertEqual(display.point_b, (150, 170))

    def test_counting_line_selection_rejects_zero_length_and_can_cancel(self):
        display = VideoDisplay({"video": {}, "counting": {}})
        cv2 = video_display.cv2
        keys = iter((13, ord("q")))

        def set_mouse_callback(_window, handler, state):
            handler(cv2.EVENT_LBUTTONDOWN, 10, 20, 0, state)
            handler(cv2.EVENT_LBUTTONUP, 10, 20, 0, state)

        with (
            mock.patch.object(cv2, "namedWindow"),
            mock.patch.object(cv2, "setMouseCallback", side_effect=set_mouse_callback),
            mock.patch.object(cv2, "imshow"),
            mock.patch.object(cv2, "waitKey", side_effect=lambda _delay: next(keys)),
            mock.patch.object(cv2, "getWindowProperty", return_value=1),
            mock.patch.object(cv2, "destroyWindow"),
        ):
            selected = display.select_counting_line(
                np.zeros((200, 300, 3), dtype=np.uint8)
            )

        self.assertIsNone(selected)

    def test_counting_line_selection_cancels_when_window_closes(self):
        display = VideoDisplay({"video": {}, "counting": {}})
        cv2 = video_display.cv2

        with (
            mock.patch.object(cv2, "namedWindow"),
            mock.patch.object(cv2, "setMouseCallback"),
            mock.patch.object(cv2, "imshow"),
            mock.patch.object(cv2, "waitKey", return_value=-1),
            mock.patch.object(cv2, "getWindowProperty", return_value=0),
            mock.patch.object(cv2, "destroyWindow") as destroy_window,
        ):
            selected = display.select_counting_line(
                np.zeros((200, 300, 3), dtype=np.uint8)
            )

        self.assertIsNone(selected)
        destroy_window.assert_called_once_with("Configure Counting Line")

    def test_letterbox_display_preserves_aspect_ratio_without_changing_source_size(self):
        display = VideoDisplay({"video": {"display_enabled": True}})
        source = np.zeros((1080, 1920, 3), dtype=np.uint8)
        display_frame, scale, offset_x, offset_y = display._letterbox_frame(
            source,
            max_width=1280,
            max_height=720,
        )
        self.assertEqual(display_frame.shape, (720, 1280, 3))
        self.assertAlmostEqual(scale, 2 / 3, places=6)
        self.assertEqual(offset_x, 0)
        self.assertEqual(offset_y, 0)
        self.assertEqual(source.shape, (1080, 1920, 3))

    def test_overlay_uses_current_runtime_metrics_and_tracking_ids(self):
        display = VideoDisplay(
            {
                "video": {"source_type": "video", "source_label": "park_video"},
                "counting": {"line": {"point_a": [20, 30], "point_b": [100, 120]}},
            }
        )
        cv2 = video_display.cv2
        with mock.patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            display.draw(
                np.zeros((240, 320, 3), dtype=np.uint8),
                [Track(42, (30, 40, 90, 180), 0.95)],
                entries=12,
                exits=3,
                occupancy=9,
                processing_fps=24.5,
                inference_fps=22.0,
                device="cpu",
                session_entries=2,
                session_exits=1,
            )
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("park_video", labels)
        self.assertIn("CURRENT OCCUPANCY", labels)
        self.assertIn("9", labels)
        self.assertIn("SESSION ENTRIES", labels)
        self.assertIn("SESSION EXITS", labels)
        self.assertIn("2", labels)
        self.assertIn("1", labels)
        self.assertIn("IDs 42", labels)
        self.assertIn("Lifetime 12", labels)
        self.assertIn("Lifetime 3", labels)
        self.assertIn("24.5", labels)


if __name__ == "__main__":
    unittest.main()
