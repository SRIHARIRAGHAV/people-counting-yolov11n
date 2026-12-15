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


if __name__ == "__main__":
    unittest.main()
