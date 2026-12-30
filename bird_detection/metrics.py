"""Framework-independent, single-class bounding-box evaluation.

AP uses score-ordered one-to-one matching at each IoU threshold and 101 recall
points with the monotonically interpolated precision envelope. There are no
crowd/ignore annotations in this dataset. This is a specified single-class
metric, not the complete COCO evaluator (no area ranges; maxDet=300 by default).
"""

import numpy as np


def iou_matrix(boxes1, boxes2):
    first = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    second = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(first[:, None, 2:], second[None, :, 2:]) -
                              np.maximum(first[:, None, :2], second[None, :, :2])).prod(2)
    area1 = np.maximum(0, first[:, 2:] - first[:, :2]).prod(1)
    area2 = np.maximum(0, second[:, 2:] - second[:, :2]).prod(1)
    return intersection / np.maximum(area1[:, None] + area2[None, :] - intersection, 1e-12)


def match_predictions(records, predictions, iou_threshold=0.5):
    """Match each detection to the best still-unmatched GT in the SAME image."""
    return _match_thresholds(records, predictions, [iou_threshold])[0]


def _match_thresholds(records, predictions, thresholds):
    """Reuse overlaps/sorting across thresholds without changing greedy matching.

    Images have independent GT assignments. Match in stable score order within
    each image, then merge detections into the original global score/tie order.
    Each IoU threshold retains its own matched-GT mask.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    expected = {r["image_id"]: np.asarray(r["boxes"]).reshape(-1, 4) for r in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate ground-truth image IDs")
    supplied = {p["image_id"]: p for p in predictions}
    if len(supplied) != len(predictions) or set(supplied) != set(expected):
        raise ValueError("Predictions must cover each image exactly once, including negatives")
    detections = []
    for image_id, prediction in supplied.items():
        if len(prediction["boxes"]) != len(prediction["scores"]):
            raise ValueError("Box/score lengths differ")
        boxes = np.asarray(prediction["boxes"], dtype=float).reshape(-1, 4)
        scores = np.asarray(prediction["scores"], dtype=float)
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Non-finite coordinates or invalid confidence scores")
        if (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError("Predicted boxes must have positive width and height")
        overlaps = iou_matrix(boxes, expected[image_id])
        used = np.zeros((len(thresholds), len(expected[image_id])), dtype=bool)
        hits = np.zeros((len(thresholds), len(boxes)), dtype=int)
        if len(expected[image_id]):
            rows = np.arange(len(thresholds))
            for index in np.argsort(-scores, kind="stable"):
                available = np.where(used, -1.0, overlaps[index][None, :])
                best = np.argmax(available, axis=1)
                valid = available[rows, best] >= thresholds
                hits[:, index] = valid
                used[rows[valid], best[valid]] = True
        for index, score in enumerate(scores):
            detections.append((float(score), image_id, index, hits[:, index]))
    # Explicit tie order makes scores reproducible across files and frameworks.
    detections.sort(key=lambda item: (-item[0], item[1], item[2]))
    hits = np.stack([item[3] for item in detections], axis=1) if detections else np.zeros((len(thresholds), 0), dtype=int)
    scores = np.asarray([item[0] for item in detections], dtype=float)
    image_ids = [item[1] for item in detections]
    n_gt = sum(len(boxes) for boxes in expected.values())
    return [{"tp": hits[index], "scores": scores, "image_ids": image_ids, "n_gt": n_gt}
            for index in range(len(thresholds))]


def average_precision(matched):
    n_gt = matched["n_gt"]
    if n_gt == 0:
        return None
    if not len(matched["tp"]):
        return 0.0
    tp = np.cumsum(matched["tp"])
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    values = np.zeros(101)
    valid = indices < len(envelope)
    values[valid] = envelope[indices[valid]]
    return float(values.mean())


def operating_metrics(matched, threshold):
    keep = matched["scores"] >= threshold
    tp = int(matched["tp"][keep].sum())
    fp = int(keep.sum()) - tp
    fn = matched["n_gt"] - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def choose_threshold(records, predictions):
    matched = match_predictions(records, predictions)
    candidates = [0.001, 0.01, 0.02] + [float(x) for x in np.round(np.arange(0.05, 1.0, 0.05), 2)]
    scored = [{"threshold": value, **operating_metrics(matched, value)} for value in candidates]
    # Prefer the larger threshold on exact F1 ties. Selection is ONLY on validation.
    best = max(scored, key=lambda result: (result["f1"], result["threshold"]))
    return {"selected_on": "val", "objective": "F1 at IoU=0.5", "best": best, "grid": scored}


def density_bin(count):
    if count == 0:
        return "0"
    if count <= 5:
        return "1-5"
    if count <= 20:
        return "6-20"
    if count <= 50:
        return "21-50"
    return "51+"


def evaluate(records, predictions, threshold=0.25, include_groups=True):
    matches = _match_thresholds(records, predictions, np.linspace(0.5, 0.95, 10))
    return _evaluate_matched(records, predictions, threshold, include_groups, matches)


def _evaluate_matched(records, predictions, threshold, include_groups, matches):
    matched = matches[0]
    aps = [average_precision(value) for value in matches]
    by_id = {p["image_id"]: p for p in predictions}
    errors = []
    negative_fp, n_negative = 0, 0
    for record in records:
        prediction = by_id[record["image_id"]]
        count = int((np.asarray(prediction["scores"]) >= threshold).sum())
        errors.append(abs(count - len(record["boxes"])))
        if not record["boxes"]:
            n_negative += 1
            negative_fp += count
    result = {"images": len(records), "ground_truth_birds": matched["n_gt"], "map50": aps[0],
              "map50_95": float(np.mean(aps)) if aps[0] is not None else None,
              "confidence_threshold": float(threshold), **operating_metrics(matched, threshold),
              "count_mae": float(np.mean(errors)) if errors else None,
              "negative_images": n_negative, "false_positives_on_negatives": negative_fp,
              "fp_per_negative_image": negative_fp / n_negative if n_negative else None,
              "metric_definition": "single class; 101-point interpolated AP; IoU=.50:.05:.95; maxDet from inference config; no crowd/ignore"}
    if include_groups:
        result["by_density"] = {}
        for name in ["0", "1-5", "6-20", "21-50", "51+"]:
            group = [r for r in records if density_bin(len(r["boxes"])) == name]
            if group:
                ids = {r["image_id"] for r in group}
                # Grouping selects whole images, so their match assignments are
                # unchanged. Filter the global ordering instead of rematching.
                keep = np.asarray([image_id in ids for image_id in matched["image_ids"]], dtype=bool)
                group_matches = [{"tp": value["tp"][keep], "scores": value["scores"][keep],
                                  "image_ids": [key for key in value["image_ids"] if key in ids],
                                  "n_gt": sum(len(record["boxes"]) for record in group)} for value in matches]
                result["by_density"][name] = _evaluate_matched(
                    group, [p for p in predictions if p["image_id"] in ids], threshold, False, group_matches)
    return result
