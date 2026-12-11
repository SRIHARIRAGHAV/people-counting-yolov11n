import unittest
import tempfile
from pathlib import Path
from unittest import mock
import numpy as np

from counting.line_counter import LineCounter
from tracking.bytetrack_manager import Track

from video import video_capture
from video.video_capture import VideoCapture


class _FakeCapture:
    def __init__(self, opened):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True

    def set(self, _property, _value):
        return True


class TestVideoCapture(unittest.TestCase):
    def test_windows_usb_uses_selected_index_with_supported_backends(self):
        config = {
            "video": {
                "source_type": "usb",
                "source": 1,
            }
        }
        capture = VideoCapture(config)
        capture.running = True
        failed_attempt = _FakeCapture(False)
        successful_attempt = _FakeCapture(True)
        cv2 = video_capture.cv2

        with (
            mock.patch.object(video_capture.os, "name", "nt"),
            mock.patch.object(
                cv2,
                "VideoCapture",
                side_effect=[failed_attempt, successful_attempt],
            ) as video_capture_factory,
        ):
            self.assertTrue(capture._open_capture())

        self.assertEqual(
            [call.args for call in video_capture_factory.call_args_list],
            [(1, cv2.CAP_DSHOW), (1, cv2.CAP_MSMF)],
        )
        self.assertTrue(failed_attempt.released)
        self.assertIs(capture.capture, successful_attempt)
        self.assertEqual(capture.backend_name, "Media Foundation")
        capture.release()
        self.assertTrue(successful_attempt.released)

    def test_video_validation_accepts_generated_mp4_and_avi(self):
        cv2 = video_capture.cv2
        if cv2 is None:
            self.skipTest("OpenCV is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            for suffix, codec in ((".mp4", "mp4v"), (".avi", "MJPG")):
                path = Path(tmp) / f"valid{suffix}"
                writer = cv2.VideoWriter(
                    str(path),
                    cv2.VideoWriter_fourcc(*codec),
                    12.0,
                    (160, 90),
                )
                if not writer.isOpened():
                    continue
                for _ in range(3):
                    writer.write(np.zeros((90, 160, 3), dtype=np.uint8))
                writer.release()
                self.assertEqual(
                    VideoCapture.validate_source(str(path), "video"),
                    str(path),
                )

    def test_video_validation_rejects_empty_and_corrupted_files(self):
        cv2 = video_capture.cv2
        if cv2 is None:
            self.skipTest("OpenCV is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.mp4"
            empty.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "could not open|could not decode"):
                VideoCapture.validate_source(str(empty), "video")

            corrupted = Path(tmp) / "corrupted.mp4"
            corrupted.write_bytes(b"not a valid media container")
            with self.assertRaisesRegex(ValueError, "could not open|could not decode"):
                VideoCapture.validate_source(str(corrupted), "video")

    def test_capture_uses_backpressure_queue_for_video_and_latest_queue_for_live(self):
        video_capture_instance = VideoCapture(
            {"video": {"source_type": "video", "source": "video.mp4", "queue_size": 2}}
        )
        live_capture = VideoCapture(
            {"video": {"source_type": "rtsp", "source": "rtsp://camera", "queue_size": 2}}
        )
        self.assertEqual(video_capture_instance.queue.maxsize, 2)
        self.assertEqual(live_capture.queue.maxsize, 2)
        self.assertFalse(video_capture_instance.capture_finished)

    def test_decoded_recorded_video_frames_preserve_line_crossing_sequence(self):
        cv2 = video_capture.cv2
        if cv2 is None:
            self.skipTest("OpenCV is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crossing.mp4"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                12.0,
                (320, 240),
            )
            if not writer.isOpened():
                self.skipTest("MP4 codec is unavailable")
            for x in range(260, 59, -20):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.rectangle(frame, (x - 10, 80), (x + 10, 180), (255, 255, 255), -1)
                writer.write(frame)
            writer.release()

            line_a, line_b = LineCounter.scale_line_for_frame(
                (320.0, 360.0),
                (320.0, 720.0),
                320,
                240,
                640.0,
                720.0,
            )
            config = {
                "counting": {
                    "line": {"point_a": list(line_a), "point_b": list(line_b)},
                    "entry_direction": "a_to_b",
                    "exit_direction": "b_to_a",
                    "crossing_confirmation_frames": 1,
                    "duplicate_cooldown_seconds": 0.0,
                    "camera_id": "video_session",
                    "session_only": True,
                    "persistence_path": ":memory:",
                }
            }
            counter = LineCounter(config)
            capture = cv2.VideoCapture(str(path))
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                center_x = 260 - frame_index * 20
                events = counter.process_tracks([
                    Track(801, (center_x - 10, 80, center_x + 10, 180), 0.9)
                ])
                frame_index += 1
            capture.release()

            self.assertEqual(frame_index, 11)
            self.assertEqual(counter.session_entries, 1)
            self.assertEqual(counter.current_occupancy, 1)
            counter.occupancy.close()


if __name__ == "__main__":
    unittest.main()
