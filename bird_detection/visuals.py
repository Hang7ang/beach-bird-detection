"""Inspectable augmentation and ground-truth/prediction figures."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import augment, records_for_split
from .metrics import density_bin, evaluate
from .utils import write_json


def draw_boxes(image, boxes, color, scores=None):
    draw = ImageDraw.Draw(image)
    for index, box in enumerate(boxes):
        draw.rectangle(tuple(float(value) for value in box), outline=color, width=2)
        if scores is not None:
            text = f"{scores[index]:.2f}"
            x, y = max(0, int(box[0])), max(0, int(box[1]) - 12)
            draw.rectangle((x, y, x + 34, y + 12), fill="black")
            draw.text((x + 1, y), text, fill=color)
    return image


def draw_prediction(record, prediction, threshold, path, show_ground_truth=True, smoke=False):
    with Image.open(record["path"]) as source:
        image = source.convert("RGB")
    keep = [index for index, score in enumerate(prediction["scores"]) if score >= threshold]
    predicted = draw_boxes(image.copy(), [prediction["boxes"][i] for i in keep], "#ff5b54",
                           [prediction["scores"][i] for i in keep])
    panels = []
    labels = []
    if show_ground_truth:
        panels.append(draw_boxes(image.copy(), record["boxes"], "#32d583"))
        labels.append(f"Ground truth: {len(record['boxes'])} birds (green)")
    panels.append(predicted)
    labels.append(f"Prediction: {len(keep)} birds (red), confidence >= {threshold:.3f}")
    header = 60
    canvas = Image.new("RGB", (image.width * len(panels), image.height + header), "#101828")
    draw = ImageDraw.Draw(canvas)
    prefix = "SMOKE TEST / RANDOM INITIALIZATION - " if smoke else ""
    draw.text((10, 8), prefix + record["image_id"], fill="white")
    for index, (panel, label) in enumerate(zip(panels, labels)):
        draw.text((index * image.width + 10, 32), label, fill="white")
        canvas.paste(panel, (index * image.width, header))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def augmentation_preview(data_dir, output, seed=42):
    records = records_for_split(data_dir, "train")
    # Fixed examples depend on GT density, not any trained model's performance.
    selected = []
    for condition in [lambda n: n == 0, lambda n: 1 <= n <= 5, lambda n: 6 <= n <= 20, lambda n: n >= 21]:
        selected.append(next(record for record in records if condition(len(record["boxes"]))))
    size, header = 320, 28
    canvas = Image.new("RGB", (size * 3, (size + header) * len(selected)), "#101828")
    draw = ImageDraw.Draw(canvas)
    for row, record in enumerate(selected):
        with Image.open(record["path"]) as source:
            original = source.convert("RGB")
        for column, level in enumerate(["A0", "A1", "A2"]):
            # Same RNG stream for A1/A2 guarantees their shared transformations agree.
            image, boxes = augment(original, record["boxes"], level, np.random.default_rng(seed + row))
            draw_boxes(image, boxes, "#32d583")
            image = image.resize((size, size))
            x, y = column * size, row * (size + header)
            draw.text((x + 5, y + 6), f"{level} | {record['image_id']} | {len(boxes)} birds", fill="white")
            canvas.paste(image, (x, y + header))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    write_json(output.with_suffix(".json"), {"split": "train", "seed": seed,
                                            "image_ids": [record["image_id"] for record in selected]})
    print(f"Saved {output}", flush=True)


def prediction_examples(records, predictions, threshold, output_dir, count=8, smoke=False):
    output_dir = Path(output_dir)
    by_id = {prediction["image_id"]: prediction for prediction in predictions}
    scored = []
    for record in records:
        metrics = evaluate([record], [by_id[record["image_id"]]], threshold, include_groups=False)
        scored.append({"image_id": record["image_id"], "density": density_bin(len(record["boxes"])),
                       "tp": metrics["tp"], "fp": metrics["fp"], "fn": metrics["fn"],
                       "errors": metrics["fp"] + metrics["fn"]})
    choices, reasons = [], {}
    for density in ["0", "1-5", "6-20", "21-50", "51+"]:
        candidates = [row for row in scored if row["density"] == density]
        if candidates:
            # Same representative IDs across models on the same split.
            name = min(row["image_id"] for row in candidates)
            choices.append(name)
            reasons[name] = "fixed first filename in GT density bin " + density
    ordered = sorted(scored, key=lambda row: (-row["errors"], row["image_id"]))
    if scored:
        best = min(scored, key=lambda row: (row["errors"], -row["tp"], row["image_id"]))
        ordered.insert(0, best)
    for row in ordered:
        if row["image_id"] not in choices:
            choices.append(row["image_id"])
            reasons[row["image_id"]] = "lowest error example" if row is ordered[0] else "high error example"
        if len(choices) >= count:
            break
    choices = choices[:count]
    record_map = {record["image_id"]: record for record in records}
    for index, name in enumerate(choices):
        draw_prediction(record_map[name], by_id[name], threshold, output_dir / f"{index + 1:02d}_{Path(name).stem}.png", smoke=smoke)
    write_json(output_dir / "selection.json", [{**next(row for row in scored if row["image_id"] == name),
                                                "selection_reason": reasons[name]} for name in choices])
    write_json(output_dir / "per_image_errors.json", scored)
