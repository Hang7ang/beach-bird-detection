"""Command line entry point. Run from deep_learning: python -m bird_detection."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .utils import DEFAULT_DATA, DEFAULT_OUTPUT, PROJECT_DIR, environment, read_json, write_json

# Keep downloads, settings and plotting caches in this project.
for name, folder in [("TORCH_HOME", "torch"), ("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib")]:
    os.environ.setdefault(name, str(PROJECT_DIR / ".cache" / folder))
    Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    if name == "YOLO_CONFIG_DIR":
        (Path(os.environ[name]) / "Ultralytics").mkdir(parents=True, exist_ok=True)


def common(parser):
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)


def training_options(parser, matrix=False):
    common(parser)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    if matrix:
        parser.add_argument("--models", nargs="+", choices=["yolo", "fasterrcnn"], default=["yolo", "fasterrcnn"])
        parser.add_argument("--augmentations", nargs="+", choices=["A0", "A1", "A2"], default=["A0", "A1", "A2"])
        parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    else:
        parser.add_argument("--model", required=True, choices=["yolo", "fasterrcnn"])
        parser.add_argument("--augmentation", choices=["A0", "A1", "A2"], default="A0")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--name", help="Optional run folder name")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--workers", type=int, default=0, help="0 is portable on Windows and Colab")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, help="Default: YOLO 1e-3; Faster R-CNN 1e-4")
    parser.add_argument("--limit-train", type=int, help="Optional reproducible training subset; recorded in config")
    parser.add_argument("--limit-val", type=int, help="Optional validation subset for development")
    parser.add_argument("--no-pretrained", action="store_true", help="Use random weights (not recommended for formal experiments)")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, 4 train/4 val, 128px, random weights; excluded from formal tables")
    parser.add_argument("--resume", action="store_true", help="Resume from last completed epoch with matching options")


def validate_training(parser, args):
    for name in ["epochs", "batch_size", "threads", "limit_train", "limit_val"]:
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0 or args.image_size < 128 or args.image_size % 32:
        parser.error("workers must be >=0 and image size must be >=128 and divisible by 32")
    if args.lr is not None and args.lr <= 0:
        parser.error("learning rate must be positive")
    seeds = args.seeds if hasattr(args, "seeds") else [args.seed]
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        parser.error("seeds must be in [0, 2**32-1]")
    if getattr(args, "name", None) and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        parser.error("run name can contain letters, digits, underscore, hyphen and dot only")
    if getattr(args, "name", None) in {".", ".."}:
        parser.error("invalid run name")


def run_matrix(args):
    for seed in args.seeds:
        for model in args.models:
            for augmentation in args.augmentations:
                command = [sys.executable, "-m", "bird_detection", "train", "--model", model,
                           "--augmentation", augmentation, "--seed", str(seed)]
                for field in ["data_dir", "output", "epochs", "batch_size", "image_size", "device", "workers", "threads", "lr", "limit_train", "limit_val"]:
                    value = getattr(args, field)
                    if value is not None:
                        command.extend(["--" + field.replace("_", "-"), str(value)])
                for field in ["smoke", "no_pretrained"]:
                    if getattr(args, field):
                        command.append("--" + field.replace("_", "-"))
                name = f"{model}_{augmentation}_seed{seed}" + ("_smoke" if args.smoke else "")
                if args.resume and (args.output / name / "last.pt").exists():
                    command.append("--resume")
                print(f"\nStarting {name}", flush=True)
                subprocess.run(command, check=True)
    from .reporting import summarize
    summarize(args.output, "val")


def main():
    parser = argparse.ArgumentParser(description="Bird detection: architecture and augmentation experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check installed packages and GPU availability")
    gpu_check = sub.add_parser("gpu-check", help="Check NMS, RoIAlign and both model training paths without using dataset images")
    gpu_check.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    gpu_check.add_argument("--expect-rocm", action="store_true", help="Reject CPU and NVIDIA builds when checking an AMD setup")
    gpu_check.add_argument("--image-size", type=int, default=256)
    gpu_check.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "gpu_check.json")
    audit = sub.add_parser("audit", help="Validate image/label pairs, split source groups and duplicate hashes")
    common(audit)
    audit.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "dataset_audit.json")
    preview = sub.add_parser("preview", help="Draw the three augmentation settings with bounding boxes")
    common(preview)
    preview.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "augmentation_preview.png")
    preview.add_argument("--seed", type=int, default=42)
    training_options(sub.add_parser("train", help="Train one specified experiment"))
    training_options(sub.add_parser("run-matrix", help="Sequential architecture x augmentation experiments"), matrix=True)
    for name in ["evaluate", "evaluate-matrix"]:
        evaluation = sub.add_parser(name, help="Evaluate frozen best checkpoint with validation-selected threshold")
        evaluation.add_argument("--run-dir" if name == "evaluate" else "--output", type=Path,
                                required=name == "evaluate", default=None if name == "evaluate" else DEFAULT_OUTPUT)
        evaluation.add_argument("--split", choices=["val", "test"], default="val")
        evaluation.add_argument("--data-dir", type=Path, default=None, help="Override dataset location after moving a run")
        evaluation.add_argument("--device", default="auto")
        evaluation.add_argument("--threads", type=int, default=4)
        evaluation.add_argument("--examples", type=int, default=8)
    prediction = sub.add_parser("predict", help="Draw detections on one image for the demo")
    prediction.add_argument("--run-dir", type=Path, required=True)
    prediction.add_argument("--image", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "demo_prediction.png")
    prediction.add_argument("--device", default="auto")
    prediction.add_argument("--threads", type=int, default=4)
    summary = sub.add_parser("summarize", help="Create CSV, Markdown and figures from real, non-smoke results")
    summary.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    summary.add_argument("--split", choices=["val", "test"], default="val")
    packaging = sub.add_parser("package", help="ZIP source and docs, excluding weights, data and results")
    packaging.add_argument("--output", type=Path, default=PROJECT_DIR.parent / "submission_deep_learning.zip")
    args = parser.parse_args()
    if args.command in {"train", "run-matrix"}:
        validate_training(parser, args)
    if hasattr(args, "threads") and args.threads < 1:
        parser.error("threads must be positive")
    if hasattr(args, "examples") and args.examples < 1:
        parser.error("examples must be positive")
    if args.command == "gpu-check" and (args.image_size < 128 or args.image_size % 32):
        parser.error("image size must be >=128 and divisible by 32")
    if args.command == "doctor":
        report = environment()
        try:
            import torch
            from torchvision.ops import nms
            nms(torch.tensor([[0., 0., 10., 10.]]), torch.tensor([0.5]), 0.5)
            report.update({"cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
                           "torch_hip_build": torch.version.hip,
                           "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                           "torchvision_nms": "OK"})
        except (ImportError, RuntimeError, OSError) as error:
            report["error"] = str(error)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if "error" in report or report["ultralytics"] == "not installed":
            raise SystemExit(1)
    elif args.command == "gpu-check":
        from .gpu_checks import run_checks
        run_checks(args)
    elif args.command == "audit":
        from .data import dataset_audit
        result = dataset_audit(args.data_dir)
        write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "preview":
        from .visuals import augmentation_preview
        augmentation_preview(args.data_dir, args.output, args.seed)
    elif args.command == "train":
        from .engine import train
        train(args)
    elif args.command == "run-matrix":
        run_matrix(args)
    elif args.command == "evaluate":
        from .engine import evaluate_run
        evaluate_run(args)
    elif args.command == "evaluate-matrix":
        from .engine import evaluate_run
        found = 0
        for config_path in sorted(args.output.glob("*/config.json")):
            if read_json(config_path).get("smoke"):
                continue
            args.run_dir = config_path.parent
            evaluate_run(args)
            found += 1
        if not found:
            raise ValueError("No non-smoke runs found")
        from .reporting import summarize
        summarize(args.output, args.split)
    elif args.command == "predict":
        from .engine import predict_image
        predict_image(args)
    elif args.command == "summarize":
        from .reporting import summarize
        summarize(args.output, args.split)
    elif args.command == "package":
        from .reporting import package_source
        package_source(args.output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. The last completed epoch can be resumed with the same options and --resume.", file=sys.stderr)
        raise SystemExit(130)
