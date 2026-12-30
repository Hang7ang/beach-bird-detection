"""Strict YOLO-label reading, source split checks, and shared augmentation.

All bounding boxes inside this package are pixel xyxy in the original image.
The original dataset is never rewritten.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .utils import sha256_file

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
AUGMENTATIONS = {
    "A0": {"description": "No random augmentation; resize only"},
    "A1": {"horizontal_flip_probability": 0.5, "brightness_range": [0.8, 1.2], "contrast_range": [0.8, 1.2]},
    "A2": {"inherits": "A1", "blur_probability": 0.2, "blur_radius_range": [0.2, 0.8],
           "noise_probability": 0.2, "noise_sigma_range_255": [2.0, 8.0]},
}


def read_boxes(path, width, height):
    """Read class 0 labels, allowing empty negatives, rejecting invalid boxes."""
    boxes = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = np.asarray([float(x) for x in line.split()], dtype=np.float64)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: non-numeric label") from error
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError(f"{path}:{number}: expected five finite values")
        category, cx, cy, bw, bh = values
        if category != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"{path}:{number}: invalid class or normalized coordinates")
        box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        # Small rounding differences at the boundary are harmless; larger ones are errors.
        if (box < -1e-4).any() or (box > 1 + 1e-4).any():
            raise ValueError(f"{path}:{number}: box extends outside the image")
        boxes.append(np.clip(box, 0, 1) * [width, height, width, height])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def records_for_split(data_dir, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    root = Path(data_dir).resolve()
    files = sorted(p for p in (root / "images" / split).glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"No images in {root / 'images' / split}")
    records = []
    seen = set()
    for path in files:
        if path.stem in seen:
            raise ValueError(f"Duplicate image stem in split: {path.stem}")
        seen.add(path.stem)
        label = root / "labels" / split / (path.stem + ".txt")
        if not label.is_file():
            raise FileNotFoundError(f"Missing label (negative images need an empty file): {label}")
        with Image.open(path) as image:
            width, height = image.size
        boxes = read_boxes(label, width, height)
        records.append({"image_id": path.name, "path": str(path), "label_path": str(label),
                        "width": width, "height": height, "boxes": boxes.tolist()})
    orphan_labels = {p.stem for p in (root / "labels" / split).glob("*.txt")} - seen
    if orphan_labels:
        raise ValueError(f"Labels without images in {split}: {sorted(orphan_labels)[:5]}")
    return records


def dataset_audit(data_dir):
    """Audit structure and exact duplicates; fingerprint all image/label bytes.

    Hash checks do not establish absence of perceptual near-duplicates. Source
    group consistency is additionally checked when a compatible manifest exists.
    """
    root = Path(data_dir).resolve()
    result = {"data_dir": str(root), "splits": {}, "cross_split_exact_duplicates": []}
    digest = hashlib.sha256()
    seen_hashes = {}
    image_splits = {}
    for split in ("train", "val", "test"):
        records = records_for_split(root, split)
        sizes = set()
        for record in records:
            path = Path(record["path"])
            with Image.open(path) as image:
                image.verify()
            checksum = sha256_file(path)
            if checksum in seen_hashes and seen_hashes[checksum][0] != split:
                result["cross_split_exact_duplicates"].append([seen_hashes[checksum], [split, path.name]])
            seen_hashes[checksum] = (split, path.name)
            image_splits[f"images/{split}/{path.name}"] = split
            sizes.add((record["width"], record["height"]))
            for value in [split, path.name, checksum, sha256_file(record["label_path"])]:
                digest.update(value.encode("utf-8"))
                digest.update(b"\0")
        result["splits"][split] = {
            "images": len(records), "boxes": sum(len(r["boxes"]) for r in records),
            "negative_images": sum(not r["boxes"] for r in records),
            "max_birds_per_image": max(len(r["boxes"]) for r in records),
            "image_sizes": [list(size) for size in sorted(sizes)],
        }
    result["fingerprint_sha256"] = digest.hexdigest()
    result["source_group_check"] = "manifest unavailable"
    for filename in ["dataset_manifest.csv", "dataset_manifest_en.csv", "manifest.csv"]:
        manifest = root / filename
        if not manifest.exists():
            continue
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"source_group_id", "split", "image_path"} <= set(reader.fieldnames or []):
                continue
            group_splits, covered = {}, set()
            for row in reader:
                key = row["image_path"].replace("\\", "/")
                if key not in image_splits or image_splits[key] != row["split"]:
                    raise ValueError(f"Manifest does not match dataset: {key}")
                if key in covered or not row["source_group_id"].strip():
                    raise ValueError(f"Duplicate manifest row or empty source group: {key}")
                covered.add(key)
                group_splits.setdefault(row["source_group_id"], set()).add(row["split"])
            if covered != set(image_splits):
                raise ValueError("Manifest does not cover exactly the current images")
            leaks = [group for group, splits in group_splits.items() if len(splits) > 1]
            result["source_group_check"] = {"manifest": filename, "groups": len(group_splits), "leaking_groups": len(leaks)}
            if leaks:
                raise ValueError(f"Source groups cross splits: {leaks[:5]}")
        break
    if result["cross_split_exact_duplicates"]:
        raise ValueError(f"Exact duplicate images cross splits: {result['cross_split_exact_duplicates'][:5]}")
    return result


def horizontal_flip(image, boxes):
    width = image.width
    output = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    output[:, [0, 2]] = width - output[:, [2, 0]]
    return ImageOps.mirror(image), output


def augment(image, boxes, level, rng):
    """Same online PIL/NumPy pipeline for both architectures, before resizing."""
    if level not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation: {level}")
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if level == "A0":
        return image.copy(), boxes
    if rng.random() < 0.5:
        image, boxes = horizontal_flip(image, boxes)
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.8, 1.2)))
    image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.8, 1.2)))
    if level == "A2":
        if rng.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.8))))
        if rng.random() < 0.2:
            array = np.asarray(image, dtype=np.float32)
            sigma = rng.uniform(2.0, 8.0)
            array = np.clip(array + rng.normal(0, sigma, array.shape), 0, 255).astype(np.uint8)
            image = Image.fromarray(array)
    return image, boxes


def resize(image, boxes, size):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scale = np.array([size / image.width, size / image.height] * 2, dtype=np.float32)
    return image.resize((size, size), Image.Resampling.BILINEAR), boxes * scale


class BirdDataset:
    """Torch-compatible dataset with per-image/per-epoch deterministic augmentation."""

    def __init__(self, records, size=512, augmentation="A0", seed=42):
        self.records, self.size, self.augmentation, self.seed = records, size, augmentation, seed
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]
        with Image.open(record["path"]) as source:
            image = source.convert("RGB")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        image, boxes = augment(image, record["boxes"], self.augmentation, rng)
        image, boxes = resize(image, boxes, self.size)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        target = {"boxes": torch.from_numpy(boxes), "labels": torch.ones(len(boxes), dtype=torch.int64),
                  "image_id": torch.tensor(index), "iscrowd": torch.zeros(len(boxes), dtype=torch.int64)}
        target["area"] = (target["boxes"][:, 2:] - target["boxes"][:, :2]).prod(1)
        return torch.from_numpy(array), target


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
