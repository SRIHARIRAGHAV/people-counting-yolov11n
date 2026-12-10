import unittest

from evaluation.evaluate_detection import calculate_metrics, match_predictions


class TestDetectionEvaluation(unittest.TestCase):
    def test_recall_precision_and_false_counts(self):
        ground_truth = [
            {"box": [10, 10, 50, 100], "distance": "near"},
            {"box": [100, 100, 130, 180], "distance": "middle"},
            {"box": [300, 300, 320, 340], "distance": "far"},
        ]
        predictions = [
            (12, 12, 52, 102),
            (100, 100, 130, 180),
            (400, 400, 420, 440),
        ]

        tp, fn, fp, categories = match_predictions(ground_truth, predictions, 0.5)
        metrics = calculate_metrics(tp, fn, fp)

        self.assertEqual(tp, 2)
        self.assertEqual(fn, 1)
        self.assertEqual(fp, 1)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertEqual(categories["near"]["true_positives"], 1)
        self.assertEqual(categories["middle"]["true_positives"], 1)
        self.assertEqual(categories["far"]["false_negatives"], 1)


if __name__ == "__main__":
    unittest.main()
