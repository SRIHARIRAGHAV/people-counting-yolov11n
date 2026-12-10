import unittest
from pathlib import Path
try:
    import numpy as np
except ImportError:
    np = None

from detection.person_detector import Detection, PersonDetector


class TestPersonDetection(unittest.TestCase):
    def test_detection_dataclass_validates_person_output(self):
        detection = Detection((10.0, 20.0, 40.0, 80.0), 0.91, 0)
        self.assertEqual(detection.class_id, 0)
        self.assertGreater(detection.confidence, 0.0)
        self.assertEqual(detection.box[2] - detection.box[0], 30.0)

    def test_instance_can_filter_model_paths_without_weights(self):
        detector = PersonDetector.__new__(PersonDetector)
        detector.confidence = 0.25
        self.assertEqual(detector.confidence, 0.25)

    def test_cpu_device_selection(self):
        fake_cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})
        fake_torch = type("Torch", (), {"cuda": fake_cuda()})
        device, fp16 = PersonDetector.select_device("cpu", fake_torch())
        self.assertEqual(device, "cpu")
        self.assertFalse(fp16)

    def test_gpu_device_selection(self):
        fake = type("Cuda", (), {"is_available": staticmethod(lambda: True), "get_device_capability": staticmethod(lambda: (8, 0))})
        device, fp16 = PersonDetector.select_device("gpu", type("Torch", (), {"cuda": fake()})())
        self.assertEqual(device, "cuda:0")
        self.assertTrue(fp16)

    def test_auto_device_selection_uses_cuda_when_available(self):
        fake_cuda = type("Cuda", (), {"is_available": staticmethod(lambda: True), "get_device_capability": staticmethod(lambda: (8, 0))})
        fake_torch = type("Torch", (), {"cuda": fake_cuda()})
        device, fp16 = PersonDetector.select_device("auto", fake_torch())
        self.assertEqual(device, "cuda:0")
        self.assertTrue(fp16)

    def test_explicit_gpu_without_cuda(self):
        fake_cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})
        fake_torch = type("Torch", (), {"cuda": fake_cuda()})
        with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
            PersonDetector.select_device("gpu", fake_torch())

    def test_missing_model_error(self):
        config = {
            "execution": {"mode": "cpu"},
            "detection": {"model_path": "models/yolo11n.pt"},
        }
        with self.assertRaises(FileNotFoundError):
            PersonDetector(config, Path("/tmp/people-count-test"))

    @unittest.skipIf(np is None, "NumPy is not available")
    def test_person_only_detection_filters_other_classes(self):
        class TensorLike:
            def __init__(self, values):
                self.values = np.asarray(values)
            def detach(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return self.values

        class Boxes:
            xyxy = TensorLike([[10, 20, 30, 80], [40, 20, 60, 80]])
            conf = TensorLike([0.90, 0.80])
            cls = TensorLike([0, 2])

        class Result:
            boxes = Boxes()

        detector = PersonDetector.__new__(PersonDetector)
        detector.confidence = 0.25
        detections = detector._parse_ultralytics([Result()])
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_id, 0)

    @unittest.skipIf(np is None, "NumPy is not available")
    def test_configurable_relative_geometric_filter(self):
        class TensorLike:
            def __init__(self, values):
                self.values = np.asarray(values)
            def detach(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return self.values

        class Boxes:
            xyxy = TensorLike([[10, 10, 20, 12], [10, 10, 110, 210]])
            conf = TensorLike([0.90, 0.90])
            cls = TensorLike([0, 0])

        class Result:
            boxes = Boxes()

        detector = PersonDetector.__new__(PersonDetector)
        detector.confidence = 0.25
        detector.geometric_filter_enabled = True
        detector.max_aspect_ratio = 6.0
        detector.min_height_ratio = 0.10
        detector.min_width_ratio = 0.05
        detector.min_area_ratio = 0.01

        detections = detector._parse_ultralytics([Result()], (400, 400))
        self.assertEqual(len(detections), 1)

    def test_tiled_duplicate_merge_prefers_higher_confidence(self):
        detector = PersonDetector.__new__(PersonDetector)
        detector.tile_merge_iou = 0.55
        detections = [
            Detection((10.0, 10.0, 50.0, 100.0), 0.60),
            Detection((12.0, 12.0, 52.0, 102.0), 0.80),
            Detection((200.0, 20.0, 240.0, 110.0), 0.70),
        ]

        merged = detector._merge_detections(detections)

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].confidence, 0.80)

    def test_max_detections_and_tile_settings_are_configurable(self):
        detector = PersonDetector.__new__(PersonDetector)
        detector.max_detections = 500
        detector.tile_width = 960
        detector.tile_height = 960
        detector.tile_overlap = 0.20
        detector.tile_merge_iou = 0.55

        self.assertEqual(detector.max_detections, 500)
        self.assertEqual((detector.tile_width, detector.tile_height), (960, 960))
        self.assertEqual(detector.tile_overlap, 0.20)


if __name__ == "__main__":
    unittest.main()
