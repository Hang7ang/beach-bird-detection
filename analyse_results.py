"""Rebuild the portfolio figures from recorded experiment CSV files."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PALETTE = {"YOLO": "#0C8392", "Faster R-CNN": "#C66D38"}
LINE_STYLES = {"A0": ":", "A1": "--", "A2": "-"}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def model_name(method):
    return method.rsplit(" ", 1)[0]


def save_comparison(rows, output):
    labels = [row["method"] for row in rows]
    colours = [PALETTE[model_name(label)] for label in labels]
    accuracy = [float(row["AP50"]) * 100 for row in rows]
    latency = [float(row["ms_per_image"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    fig.suptitle("Beach bird detection — held-out test results", fontsize=17, weight="bold")
    for axis, values, title, xlabel, suffix in (
        (axes[0], accuracy, "Detection accuracy", "AP50 (%)", "%"),
        (axes[1], latency, "Inference latency", "Milliseconds per image", " ms"),
    ):
        bars = axis.barh(labels, values, color=colours, height=0.63)
        axis.bar_label(bars, labels=[f"{value:.2f}{suffix}" for value in values], padding=5)
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.20)
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", color="#DDE5EA", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)

    fig.savefig(output / "results.png", dpi=160, facecolor="white")
    plt.close(fig)


def save_learning_curves(rows, output):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["run"], []).append(row)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    fig.suptitle("Validation learning curves", fontsize=17, weight="bold")
    for axis, name, prefix in zip(axes, PALETTE, ("yolo_", "fasterrcnn_")):
        for augmentation, style in LINE_STYLES.items():
            matching = [row for run, values in grouped.items()
                        if run.startswith(f"{prefix}{augmentation}_") for row in values]
            matching.sort(key=lambda row: float(row["epoch"]))
            axis.plot([float(row["epoch"]) for row in matching],
                      [float(row["val_map50"]) * 100 for row in matching],
                      color=PALETTE[name], linestyle=style, linewidth=2, label=augmentation)
        axis.set_title(name, loc="left", weight="bold")
        axis.set_xlabel("Epoch")
        axis.set_xlim(1, 30)
        axis.set_ylim(0, 100)
        axis.grid(color="#DDE5EA", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Validation AP50 (%)")
    fig.savefig(output / "learning_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for generated charts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    test = load_csv(ROOT / "test_results.csv")
    curves = load_csv(ROOT / "learning_curve_data.csv")
    if len(test) != 6 or len(curves) != 180:
        raise ValueError("Expected six configurations and 180 recorded training epochs")

    save_comparison(test, args.output)
    save_learning_curves(curves, args.output)

    best = max(test, key=lambda row: float(row["AP50"]))
    fastest = min(test, key=lambda row: float(row["ms_per_image"]))
    by_method = {row["method"]: row for row in test}
    gain = (float(by_method["YOLO A2"]["AP50"]) - float(by_method["YOLO A0"]["AP50"])) * 100
    print(f"Best AP50: {best['method']} ({float(best['AP50']):.2%})")
    print(f"Fastest: {fastest['method']} ({float(fastest['ms_per_image']):.2f} ms/image)")
    print(f"YOLO A0 to A2 AP50 gain: {gain:.2f} percentage points")


if __name__ == "__main__":
    main()
