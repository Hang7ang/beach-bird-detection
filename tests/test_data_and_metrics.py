"""Small, exact correctness checks for boxes, augmentation and AP matching.

Run from deep_learning: python -m unittest discover -s tests -v
These synthetic fixtures are not experiment results.
"""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from bird_detection.data import augment, horizontal_flip, read_boxes, resize
from bird_detection.metrics import average_precision, choose_threshold, evaluate, iou_matrix, match_predictions
from bird_detection.utils import write_csv


def record(name="bird.jpg", boxes=None):
    return {"image_id": name, "boxes": [[0, 0, 10, 10]] if boxes is None else boxes}


def prediction(name="bird.jpg", boxes=None, scores=None):
    return {"image_id": name, "boxes": [[0, 0, 10, 10]] if boxes is None else boxes,
            "scores": [0.9] if scores is None else scores}


class BoxAndAugmentationTests(unittest.TestCase):
    def test_yolo_conversion_and_empty_negatives(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "label.txt"
            path.write_text("0 0.5 0.5 0.2 0.4\n")
            np.testing.assert_allclose(read_boxes(path, 100, 200), [[40, 60, 60, 140]])
            path.write_text("")
            self.assertEqual(read_boxes(path, 100, 200).shape, (0, 4))

    def test_reject_invalid_labels(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "label.txt"
            for line in ["1 .5 .5 .2 .2", "0 .5 .5 0 .2", "0 nan .5 .2 .2", "0 .95 .5 .2 .2"]:
                path.write_text(line)
                with self.assertRaises(ValueError):
                    read_boxes(path, 512, 512)

    def test_horizontal_flip_updates_boxes_and_pixels(self):
        array = np.zeros((20, 100, 3), dtype=np.uint8)
        array[:, 0] = 255
        image, boxes = horizontal_flip(Image.fromarray(array), [[10, 2, 30, 12]])
        np.testing.assert_equal(boxes, [[70, 2, 90, 12]])
        self.assertTrue((np.asarray(image)[:, -1] == 255).all())

    def test_resize_non_square_boxes(self):
        image, boxes = resize(Image.new("RGB", (100, 200)), [[10, 20, 30, 40]], 512)
        self.assertEqual(image.size, (512, 512))
        np.testing.assert_allclose(boxes, [[51.2, 51.2, 153.6, 102.4]], rtol=1e-6)

    def test_a0_identity_and_no_mutation(self):
        image = Image.new("RGB", (64, 64), (80, 90, 100))
        boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
        output, new_boxes = augment(image, boxes, "A0", np.random.default_rng(42))
        np.testing.assert_equal(np.asarray(output), np.asarray(image))
        new_boxes[0, 0] = 0
        self.assertEqual(boxes[0, 0], 10)

    def test_augmentation_reproducibility_and_geometry(self):
        image = Image.fromarray(np.random.default_rng(5).integers(0, 255, (64, 64, 3), dtype=np.uint8))
        for level in ["A1", "A2"]:
            first, boxes1 = augment(image, [[10, 20, 30, 40]], level, np.random.default_rng(99))
            second, boxes2 = augment(image, [[10, 20, 30, 40]], level, np.random.default_rng(99))
            np.testing.assert_equal(np.asarray(first), np.asarray(second))
            np.testing.assert_equal(boxes1, boxes2)
            self.assertTrue(((boxes1[:, 2:] - boxes1[:, :2]) > 0).all())
        _, boxes1 = augment(image, [[10, 20, 30, 40]], "A1", np.random.default_rng(1))
        _, boxes2 = augment(image, [[10, 20, 30, 40]], "A2", np.random.default_rng(1))
        np.testing.assert_equal(boxes1, boxes2)


class MetricTests(unittest.TestCase):
    def test_vectorized_matching_equals_reference_with_ties_and_duplicates(self):
        rng = np.random.default_rng(17)
        records, predictions = [], []
        for index, count in enumerate([0, 3, 30, 100]):
            xy = rng.uniform(0, 80, (count, 2))
            gt = np.column_stack([xy, xy + rng.uniform(2, 20, (count, 2))])
            xy = rng.uniform(0, 80, (150, 2))
            boxes = np.column_stack([xy, xy + rng.uniform(2, 20, (150, 2))])
            boxes[:count] = gt
            scores = np.round(rng.uniform(0, 1, 150), 1)  # many equal-score ties
            records.append(record(str(index), gt.tolist()))
            predictions.append(prediction(str(index), boxes.tolist(), scores.tolist()))
        expected = {r["image_id"]: r["boxes"] for r in records}
        ordered = [(score, p["image_id"], index, box) for p in predictions
                   for index, (score, box) in enumerate(zip(p["scores"], p["boxes"]))]
        ordered.sort(key=lambda value: (-value[0], value[1], value[2]))
        aps = []
        for threshold in np.linspace(0.5, 0.95, 10):
            used = {key: set() for key in expected}
            hits = []
            for _, image_id, _, box in ordered:
                overlaps = iou_matrix([box], expected[image_id])[0]
                available = [(float(overlap), i) for i, overlap in enumerate(overlaps) if i not in used[image_id]]
                best = max(available, key=lambda item: (item[0], -item[1])) if available else (-1, -1)
                hit = best[0] >= threshold
                if hit:
                    used[image_id].add(best[1])
                hits.append(int(hit))
            reference = {"tp": np.asarray(hits), "scores": np.asarray([row[0] for row in ordered]),
                         "n_gt": sum(len(value) for value in expected.values())}
            actual = match_predictions(records, predictions, float(threshold))
            np.testing.assert_array_equal(actual["tp"], reference["tp"])
            np.testing.assert_array_equal(actual["scores"], reference["scores"])
            aps.append(average_precision(reference))
        result = evaluate(records, predictions)
        self.assertEqual(result["map50"], aps[0])
        self.assertEqual(result["map50_95"], float(np.mean(aps)))

    def test_csv_accepts_new_timing_fields_after_resume(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "history.csv"
            write_csv(path, [{"epoch": 1, "train_seconds": 1},
                             {"epoch": 2, "train_seconds": 1, "metric_seconds": 0.1}])
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["metric_seconds"], "")
            self.assertEqual(rows[1]["metric_seconds"], "0.1")

    def test_perfect_detection(self):
        result = evaluate([record()], [prediction()])
        self.assertEqual(result["map50"], 1.0)
        self.assertEqual(result["map50_95"], 1.0)
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(result["count_mae"], 0.0)

    def test_no_predictions(self):
        result = evaluate([record()], [prediction(boxes=[], scores=[])])
        self.assertEqual(result["map50"], 0.0)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["count_mae"], 1.0)

    def test_duplicate_prediction_matches_once(self):
        result = evaluate([record()], [prediction(boxes=[[0, 0, 10, 10]] * 2, scores=[0.9, 0.8])])
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["precision"], 0.5)
        # A lower-scored duplicate after full recall does not reduce interpolated AP.
        self.assertEqual(result["map50"], 1.0)

    def test_higher_scored_false_positive_reduces_ap(self):
        result = evaluate([record()], [prediction(boxes=[[20, 20, 30, 30], [0, 0, 10, 10]], scores=[0.95, 0.9])])
        self.assertEqual(result["map50"], 0.5)

    def test_negatives_are_false_positives_not_true_negatives(self):
        result = evaluate([record(boxes=[])], [prediction()])
        self.assertIsNone(result["map50"])
        self.assertEqual(result["fp_per_negative_image"], 1.0)
        self.assertEqual(result["count_mae"], 1.0)

    def test_predictions_cannot_match_another_image(self):
        records = [record("positive.jpg"), record("negative.jpg", [])]
        predictions = [prediction("positive.jpg", [], []), prediction("negative.jpg")]
        result = evaluate(records, predictions)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)

    def test_match_best_unmatched_gt(self):
        records = [record(boxes=[[0, 0, 10, 10], [2, 0, 12, 10]])]
        predictions = [prediction(boxes=[[0, 0, 10, 10], [0, 0, 10, 10]], scores=[0.9, 0.8])]
        result = evaluate(records, predictions)
        self.assertEqual(result["tp"], 2)

    def test_iou_localization_thresholds(self):
        overlap = iou_matrix([[0, 0, 10, 10]], [[0, 0, 8, 10]])[0, 0]
        self.assertAlmostEqual(overlap, 0.8)
        result = evaluate([record()], [prediction(boxes=[[0, 0, 8, 10]])])
        self.assertEqual(result["map50"], 1.0)
        self.assertLess(result["map50_95"], 1.0)

    def test_missing_or_duplicate_image_prediction_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([record()], [])
        with self.assertRaises(ValueError):
            evaluate([record()], [prediction(), prediction()])

    def test_validation_threshold_filters_low_scored_false_positive(self):
        point = choose_threshold([record()], [prediction(boxes=[[0, 0, 10, 10], [20, 20, 30, 30]], scores=[0.8, 0.2])])
        self.assertEqual(point["selected_on"], "val")
        self.assertEqual(point["best"]["f1"], 1.0)
        self.assertGreater(point["best"]["threshold"], 0.2)
        self.assertLessEqual(point["best"]["threshold"], 0.8)


if __name__ == "__main__":
    unittest.main()
