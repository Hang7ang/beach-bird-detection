"""Summaries from real experiment files and a source-only submission archive."""

import csv
import zipfile
from pathlib import Path

import numpy as np

from .utils import PROJECT_DIR, read_json, write_csv, write_json


def summarize(output_dir, split="val"):
    root = Path(output_dir).resolve()
    rows, warnings, signatures = [], [], set()
    for config_path in sorted(root.glob("*/config.json")):
        config = read_json(config_path)
        if config.get("smoke"):
            continue
        result_path = config_path.parent / f"{split}_results.json"
        status_path = config_path.parent / "status.json"
        if not result_path.exists() or not status_path.exists() or read_json(status_path)["status"] != "completed":
            warnings.append(f"Not included: {config_path.parent.name} has no completed {split} result")
            continue
        result = read_json(result_path)
        metric, timing = result["metrics"], result["timing"]
        signature = tuple(str(config[key]) for key in ["dataset_fingerprint", "image_size", "epochs", "batch_size",
                          "pretrained", "limit_train", "limit_val", "nms_iou", "max_detections"])
        signatures.add(signature)
        rows.append({"run": config_path.parent.name, "model": config["architecture"], "augmentation": config["augmentation"],
                     "seed": config["seed"], "split": split, "images": metric["images"], "best_epoch": result["best_epoch"],
                     "map50": metric["map50"], "map50_95": metric["map50_95"], "precision": metric["precision"],
                     "recall": metric["recall"], "f1": metric["f1"], "count_mae": metric["count_mae"],
                     "confidence_threshold": metric["confidence_threshold"],
                     "train_seconds": result["training_seconds"],
                     "train_and_val_seconds": result["training_and_validation_seconds"],
                     "inference_ms_per_image": timing["mean_ms_per_image"], "inference_device": timing["device_name"],
                     "inference_cpu_threads": timing["cpu_threads"],
                     "training_device": read_json(config_path.parent / "environment.json")["device_name"],
                     "parameters": result["parameter_count"], "image_size": config["image_size"],
                     "epochs": config["epochs"], "batch_size": config["batch_size"],
                     "pretrained": config["pretrained"], "limit_train": config["limit_train"], "limit_val": config["limit_val"]})
    if len(signatures) > 1:
        warnings.append("Configurations differ in data, pretraining, resolution, budget, batch size or postprocessing; inspect before comparing.")
    if len({(row["inference_device"], row["inference_cpu_threads"]) for row in rows}) > 1:
        warnings.append("Inference hardware/thread settings differ; speed measurements are not directly comparable.")
    if len({row["training_device"] for row in rows}) > 1:
        warnings.append("Training hardware differs; training times are not directly comparable.")
    if not rows:
        print(f"No completed NON-SMOKE {split} results. No experiment table was fabricated.")
        return []
    folder = root / "summary"
    write_csv(folder / f"{split}_comparison.csv", rows)
    write_json(folder / f"{split}_comparison.json", {"rows": rows, "warnings": warnings})
    lines = [f"# Deep learning results ({split})", "", "Only completed, non-smoke experiments are included. All AP values are on a 0-1 scale.", ""]
    for warning in warnings:
        lines.extend(["WARNING: " + warning, ""])
    lines.extend(["| Run | mAP@0.5 | mAP@0.5:0.95 | P | R | F1 | Count MAE | Train s | ms/image |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        lines.append(f"| {row['run']} | {row['map50']:.4f} | {row['map50_95']:.4f} | {row['precision']:.4f} | "
                     f"{row['recall']:.4f} | {row['f1']:.4f} | {row['count_mae']:.3f} | "
                     f"{row['train_seconds']:.1f} | {row['inference_ms_per_image']:.2f} |")
    lines.extend(["", "Training time sums measured training epochs; train_and_val_seconds in CSV additionally includes per-epoch validation (excludes checkpoint IO).",
                  "Confidence thresholds maximize validation F1 and remain fixed for test evaluation.",
                  "Single-class AP uses 101 recall points, IoU=.50:.05:.95, at most 300 detections per image and confidence floor .001.",
                  "This does not implement full COCO area/crowd/ignore evaluation or AP@maxDet=100.",
                  "Architecture, capacity, frozen layers and pretraining differ; this is a comparison of specified model configurations."])
    (folder / f"{split}_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Aggregate only experiments with matching conditions, using sample SD (ddof=1).
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ["model", "augmentation", "image_size", "epochs", "batch_size", "pretrained", "limit_train", "limit_val"])
        groups.setdefault(key, []).append(row)
    aggregated = []
    if len(signatures) == 1:
        for key, group in groups.items():
            entry = {"model": key[0], "augmentation": key[1], "n_seeds": len(group),
                     "seeds": ",".join(str(row["seed"]) for row in group)}
            for field in ["map50", "map50_95", "f1", "count_mae"]:
                values = [row[field] for row in group]
                entry[field + "_mean"] = float(np.mean(values))
                entry[field + "_sample_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            aggregated.append(entry)
        write_csv(folder / f"{split}_seed_aggregate.csv", aggregated)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(max(13, len(rows) * 1.3), 5), layout="constrained")
    if any(row["limit_val"] is not None or row["limit_train"] is not None for row in rows):
        figure.suptitle("SUBSET EXPERIMENTS - inspect sample counts and configs before drawing conclusions", fontsize=10)
    labels = []
    for row in rows:
        model_label = row["model"].replace(" ResNet50-FPN", "\nResNet50-FPN")
        labels.append(f"{model_label}\n{row['augmentation']} / seed {row['seed']}")
    bars = axes[0].bar(np.arange(len(rows)), [row["map50"] for row in rows], color="#2474b5")
    axes[0].bar_label(bars, labels=[f"{row['map50']:.4f}" for row in rows], padding=3, fontsize=8)
    axes[0].set(ylim=(0, 1), ylabel="mAP@0.5", title=f"Bird detection: {split}")
    axes[0].set_xticks(np.arange(len(rows)), labels, fontsize=8)
    middle_x = (min(row["inference_ms_per_image"] for row in rows) + max(row["inference_ms_per_image"] for row in rows)) / 2
    for row in rows:
        axes[1].scatter(row["inference_ms_per_image"], row["map50"], s=50)
    # Separate labels for nearly identical AP/latency without moving the points.
    for right_side in [False, True]:
        group = sorted([row for row in rows if (row["inference_ms_per_image"] >= middle_x) == right_side],
                       key=lambda row: (row["map50"], row["run"]))
        for row, y in zip(group, np.linspace(0.35, 0.88, len(group))):
            axes[1].annotate(row["run"], (row["inference_ms_per_image"], row["map50"]),
                             xytext=(0.97 if right_side else 0.03, y), textcoords="axes fraction",
                             ha="right" if right_side else "left", va="center", fontsize=8,
                             arrowprops={"arrowstyle": "-", "color": "#98a2b3", "lw": 0.7},
                             bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})
    axes[1].set(xlabel="Inference latency (ms/image, batch=1)", ylabel="mAP@0.5", ylim=(0, 1), title="Accuracy and measured latency")
    figure.savefig(folder / f"{split}_comparison.png", dpi=180)
    plt.close(figure)
    for config_path in sorted(root.glob("*/config.json")):
        config = read_json(config_path)
        history = config_path.parent / "history.json"
        if config.get("smoke") or not history.exists():
            continue
        values = read_json(history)
        figure, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
        axes[0].plot([row["epoch"] for row in values], [row["loss"] for row in values])
        axes[0].set(xlabel="Epoch", ylabel="Training loss", title=config_path.parent.name)
        axes[1].plot([row["epoch"] for row in values], [row["val_map50"] for row in values], label="mAP@0.5")
        axes[1].plot([row["epoch"] for row in values], [row["val_map50_95"] for row in values], label="mAP@0.5:0.95")
        axes[1].set(xlabel="Epoch", ylabel="Validation AP", ylim=(0, 1))
        axes[1].legend()
        figure.savefig(config_path.parent / "learning_curves.png", dpi=160)
        plt.close(figure)
    print(f"Saved {folder / (split + '_comparison.csv')}")
    return rows


def package_source(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    allowed = {".py", ".md", ".txt", ".bib", ".ps1", ".sh"}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PROJECT_DIR.rglob("*")):
            relative = path.relative_to(PROJECT_DIR)
            if any(part == "outputs" or part.startswith("outputs_") or
                   part in {".cache", "__pycache__", ".venv", "Ultralytics"} for part in relative.parts):
                continue
            if path.is_file() and path.suffix.lower() in allowed:
                archive.write(path, Path("deep_learning") / relative)
    if output.stat().st_size >= 25 * 1024 * 1024:
        raise ValueError("Source ZIP exceeds the 25 MB assignment limit")
    print(f"Saved source only: {output} ({output.stat().st_size / 1024:.1f} KiB)")
