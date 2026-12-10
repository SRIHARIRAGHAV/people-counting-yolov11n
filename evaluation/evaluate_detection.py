"""Offline person-detection evaluation against manually annotated frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.person_detector import PersonDetector


def box_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def match_predictions(
    ground_truth: Iterable[dict],
    predictions: Iterable[tuple[float, float, float, float]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int, dict[str, dict[str, int]]]:
    gt_items = list(ground_truth)
    pred_items = list(predictions)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    pairs: list[tuple[float, int, int]] = []

    for gt_index, gt in enumerate(gt_items):
        gt_box = tuple(float(value) for value in gt["box"])
        for pred_index, pred_box in enumerate(pred_items):
            iou = box_iou(gt_box, pred_box)
            if iou >= iou_threshold:
                pairs.append((iou, gt_index, pred_index))

    for _iou, gt_index, pred_index in sorted(pairs, reverse=True):
        if gt_index not in matched_gt and pred_index not in matched_pred:
            matched_gt.add(gt_index)
            matched_pred.add(pred_index)

    true_positives = len(matched_gt)
    false_negatives = len(gt_items) - true_positives
    false_positives = len(pred_items) - len(matched_pred)

    categories: dict[str, dict[str, int]] = {}
    for gt_index, gt in enumerate(gt_items):
        category = str(gt.get("distance", "unknown")).lower()
        record = categories.setdefault(
            category,
            {"true_positives": 0, "false_negatives": 0, "false_positives": 0},
        )
        if gt_index in matched_gt:
            record["true_positives"] += 1
        else:
            record["false_negatives"] += 1

    for pred_index in range(len(pred_items)):
        if pred_index in matched_pred:
            continue
        false_positive_category = "unknown"
        closest_category = None
        closest_iou = 0.0
        for gt_index, gt in enumerate(gt_items):
            iou = box_iou(
                tuple(float(value) for value in gt["box"]),
                pred_items[pred_index],
            )
            if iou > closest_iou:
                closest_iou = iou
                closest_category = str(gt.get("distance", "unknown")).lower()
        if closest_category is not None:
            false_positive_category = closest_category
        record = categories.setdefault(
            false_positive_category,
            {"true_positives": 0, "false_negatives": 0, "false_positives": 0},
        )
        record["false_positives"] += 1

    return true_positives, false_negatives, false_positives, categories


def calculate_metrics(
    true_positives: int,
    false_negatives: int,
    false_positives: int,
) -> dict[str, float | int]:
    ground_truth = true_positives + false_negatives
    predicted = true_positives + false_positives
    recall = true_positives / ground_truth if ground_truth else 0.0
    precision = true_positives / predicted if predicted else 0.0
    return {
        "true_positives": true_positives,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "ground_truth": ground_truth,
        "predicted": predicted,
        "recall": recall,
        "precision": precision,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO person detection")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--image-width", type=int)
    parser.add_argument("--image-height", type=int)
    parser.add_argument("--max-detections", type=int)
    parser.add_argument("--tiled", action="store_true")
    return parser.parse_args()


def load_config(project_root: Path, relative_path: str) -> dict:
    import yaml

    path = project_root / relative_path
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML object: {path}")
    return config


def main() -> int:
    args = parse_args()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read and evaluate annotated frames.") from exc
    config = load_config(PROJECT_ROOT, args.config)
    detection = config.setdefault("detection", {})

    if args.confidence is not None:
        detection["confidence"] = args.confidence
    if args.image_width is not None:
        detection["image_width"] = args.image_width
    if args.image_height is not None:
        detection["image_height"] = args.image_height
    if args.max_detections is not None:
        detection["max_detections"] = args.max_detections
    if args.tiled:
        detection.setdefault("tiled_inference", {})["enabled"] = True

    with (PROJECT_ROOT / args.ground_truth).open("r", encoding="utf-8") as handle:
        ground_truth = json.load(handle)

    detector = PersonDetector(config, PROJECT_ROOT)
    total_tp = 0
    total_fn = 0
    total_fp = 0
    category_totals: dict[str, dict[str, int]] = {}

    frames = ground_truth.get("frames", []) if isinstance(ground_truth, dict) else ground_truth
    for frame_entry in frames:
        image_path = PROJECT_ROOT / str(frame_entry["image"])
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Annotated frame not found: {image_path}")
        predictions = detector.detect(frame)
        prediction_boxes = [detection.box for detection in predictions]
        tp, fn, fp, categories = match_predictions(
            frame_entry.get("persons", []),
            prediction_boxes,
            args.iou,
        )
        total_tp += tp
        total_fn += fn
        total_fp += fp
        for category, values in categories.items():
            totals = category_totals.setdefault(
                category,
                {"true_positives": 0, "false_negatives": 0, "false_positives": 0},
            )
            for key in totals:
                totals[key] += values[key]

    overall = calculate_metrics(total_tp, total_fn, total_fp)
    categories_output: dict[str, dict[str, float | int]] = {}
    for category, values in category_totals.items():
        categories_output[category] = calculate_metrics(
            values["true_positives"],
            values["false_negatives"],
            values["false_positives"],
        )

    result = {
        "model": str(detector.model_path),
        "confidence": detector.confidence,
        "iou": detector.iou,
        "image_size": list(detector.image_size),
        "max_detections": detector.max_detections,
        "tiled_inference": detector.tiled_inference_enabled,
        "matching_iou": args.iou,
        "frame_count": len(frames),
        "overall": overall,
        "categories": categories_output,
    }

    print(json.dumps(result, indent=2))
    if args.output:
        output_path = PROJECT_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
