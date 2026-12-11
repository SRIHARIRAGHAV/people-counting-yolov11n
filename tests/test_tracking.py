import unittest
import tempfile
import numpy as np
from pathlib import Path

from tracking.bytetrack_manager import ByteTrackManager, Track
from video.video_capture import VideoCapture


class DetectionLike:
    def __init__(self, track_id, box, confidence):
        self.track_id = track_id
        self.box = box
        self.confidence = confidence


class TestTracking(unittest.TestCase):
    def test_tracking_ids_are_preserved(self):
        manager = ByteTrackManager({"tracking": {}})
        detections = [DetectionLike(7, (10, 20, 30, 100), 0.88)]
        tracks = manager.update_tracks(detections)
        self.assertEqual(len(tracks), 1)
        self.assertIsInstance(tracks[0], Track)
        self.assertEqual(tracks[0].track_id, 7)

    def test_missing_detections_return_empty_tracks(self):
        manager = ByteTrackManager({"tracking": {}})
        tracks = manager.update_tracks([])
        self.assertEqual(tracks, [])

    def test_temporary_occlusion_support_uses_track_interface(self):
        manager = ByteTrackManager({"tracking": {"track_buffer": 3, "iou_thresh": 0.45, "conf_thresh": 0.25}})
        detection = DetectionLike(1, (10, 20, 30, 100), 0.88)
        first = manager.update(object(), [detection])
        manager.update(object(), [])
        manager.update(object(), [detection])
        self.assertEqual(first[0].track_id, 1)

    def test_invalid_video_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            VideoCapture.validate_source("missing-video.mp4", "video")

    def test_valid_usb_source_is_accepted(self):
        self.assertEqual(VideoCapture.validate_source("0", "usb"), "0")

    def test_track_requires_configurable_confirmation_hits(self):
        manager = ByteTrackManager({
            "tracking": {"min_track_hits": 3, "conf_thresh": 0.25}
        })
        detection = DetectionLike(9, (10, 20, 30, 100), 0.88)
        self.assertEqual(manager.update_tracks([detection]), [])
        self.assertEqual(manager.update_tracks([detection]), [])
        confirmed = manager.update_tracks([detection])
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].track_id, 9)
        self.assertEqual(confirmed[0].hit_count, 3)

    def test_tracker_threshold_uses_detector_confidence_when_not_overridden(self):
        detector = type(
            "DetectorLike",
            (),
            {
                "confidence": 0.20,
                "project_root": Path.cwd(),
            },
        )()
        manager = ByteTrackManager(
            {"tracking": {"tracker": "bytetrack", "conf_thresh": 0.35}},
            detector,
        )
        self.assertEqual(manager.conf_thresh, 0.35)

    def test_tiled_detections_can_use_ultralytics_bytetrack(self):
        detector = type(
            "DetectorLike",
            (),
            {"tiled_inference_enabled": True, "project_root": Path.cwd()},
        )()
        manager = ByteTrackManager(
            {
                "tracking": {
                    "tracker": "bytetrack",
                    "track_buffer": 30,
                    "track_high_thresh": 0.25,
                    "track_low_thresh": 0.10,
                    "match_thresh": 0.8,
                    "new_track_thresh": 0.25,
                    "conf_thresh": 0.25,
                    "iou_thresh": 0.45,
                }
            },
            detector,
        )
        from detection.person_detector import Detection

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        detections = [Detection((100, 100, 150, 240), 0.90, 0)]
        tracks = manager.update_tiled_with_bytetrack(frame, detections)

        self.assertEqual(len(tracks), 1)
        self.assertGreater(tracks[0].track_id, 0)


if __name__ == "__main__":
    unittest.main()
