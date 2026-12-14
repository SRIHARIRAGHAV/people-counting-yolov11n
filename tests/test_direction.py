import unittest

from counting.direction_detector import DirectionDetector


class TestDirection(unittest.TestCase):
    def test_dead_zone_cancels_pending_crossing_candidate(self):
        detector = DirectionDetector((0, 100), (200, 100), 3, dead_zone=5)
        detector.update(5, (50, 80))
        detector.update(5, (50, 120))
        self.assertIn(5, detector.candidates)
        self.assertIsNone(detector.update(5, (50, 100)))
        self.assertNotIn(5, detector.candidates)

    def test_entry_direction_for_horizontal_line(self):
        detector = DirectionDetector((0, 100), (200, 100), 1)
        self.assertIsNone(detector.update(1, (50, 80)))
        direction = detector.update(1, (50, 120))
        self.assertEqual(direction, "a_to_b")

    def test_turn_around_is_ignored(self):
        detector = DirectionDetector((0, 100), (200, 100), 3)
        detector.update(2, (50, 80))
        detector.update(2, (50, 120))
        self.assertIsNone(detector.update(2, (50, 80)))
        self.assertIsNone(detector.update(2, (50, 120)))

    def test_confirmed_exit_direction(self):
        detector = DirectionDetector((0, 100), (200, 100), 2)
        detector.update(3, (50, 120))
        detector.update(3, (50, 80))
        direction = detector.update(3, (50, 80))
        self.assertEqual(direction, "b_to_a")

    def test_dead_zone_prevents_near_line_switches(self):
        detector = DirectionDetector((0, 100), (200, 100), 1, dead_zone=5)
        self.assertIsNone(detector.update(4, (50, 96)))
        self.assertIsNone(detector.update(4, (50, 104)))
        self.assertIsNone(detector.update(4, (50, 96)))

    def test_vertical_line_segment_rejects_outside_endpoint(self):
        detector = DirectionDetector((100, 100), (100, 300), 1)
        detector.update(10, (50, 50))
        direction = detector.update(10, (150, 50))
        self.assertIsNone(direction)

    def test_vertical_line_crossing_is_detected(self):
        detector = DirectionDetector((100, 100), (100, 300), 1)
        detector.update(11, (50, 200))
        direction = detector.update(11, (150, 200))
        self.assertEqual(direction, "b_to_a")

    def test_diagonal_line_crossing_is_detected(self):
        detector = DirectionDetector((100, 100), (300, 300), 1)
        detector.update(12, (50, 150))
        direction = detector.update(12, (350, 250))
        self.assertEqual(direction, "b_to_a")

    def test_camera_side_mapping_returns_entry_and_exit(self):
        detector = DirectionDetector(
            (0, 100),
            (200, 100),
            1,
            towards_side="b",
            away_side="a",
        )
        detector.update(13, (50, 80))
        self.assertEqual(detector.update(13, (50, 120)), "entry")
        self.assertEqual(detector.update(13, (50, 80)), "exit")

    def test_fast_crossing_and_temporary_loss_preserve_confirmation(self):
        detector = DirectionDetector((0, 100), (200, 100), 2)
        detector.update(14, (50, 80))
        detector.update(14, (150, 130))
        detector.update(14, (150, 135))
        self.assertIn(14, detector.track_sides)


if __name__ == "__main__":
    unittest.main()
