import unittest
from unittest import mock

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
                "resize_width": 640,
                "resize_height": 480,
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


if __name__ == "__main__":
    unittest.main()
