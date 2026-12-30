"""Training, checkpoint restoration, shared inference, and final evaluation."""

import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import AUGMENTATIONS, BirdDataset, collate, dataset_audit, records_for_split, resize
from .metrics import choose_threshold, evaluate
from .models import build_model, native_rocm_roi_align_enabled, predict_tensor, to_original, training_loss
from .utils import environment, read_json, write_csv, write_json


def select_device(requested):
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a GPU through CUDA/ROCm. Check the active environment and driver; see README_CN.md or README_WSL_ROCM_CN.md.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This experiment supports cpu and cuda[:index]")
    return device


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Some detector operators have no deterministic CUDA backward implementation.
    torch.use_deterministic_algorithms(True, warn_only=True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pinned_memory_supported(device):
    # WSL's ROCm memory path may not support host-pinned memory/UVA. Ordinary
    # pageable memory is portable and does not alter images, labels or precision.
    wsl_rocm = bool(torch.version.hip) and "microsoft" in platform.release().lower()
    return device.type == "cuda" and not wsl_rocm


def subset(records, limit, seed):
    if limit is None or limit >= len(records):
        return records
    indices = sorted(np.random.default_rng(seed).choice(len(records), limit, replace=False).tolist())
    return [records[index] for index in indices]


@torch.inference_mode()
def predict_records(model, config, records, device, warmup=3):
    model.eval()

    def one(record, image):
        synchronize(device)
        start = time.perf_counter()
        image, _ = resize(image, [], config["image_size"])
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        tensor = torch.from_numpy(array).to(device)
        boxes, scores = predict_tensor(model, config["model"], tensor, config)
        result = to_original(boxes, scores, record, config)
        synchronize(device)
        return result, time.perf_counter() - start

    if not records:
        raise ValueError("Cannot evaluate an empty split")
    with Image.open(records[0]["path"]) as source:
        first_image = source.convert("RGB")
    for _ in range(warmup):
        one(records[0], first_image)
    predictions, seconds = [], []
    for index, record in enumerate(records):
        with Image.open(record["path"]) as source:
            image = source.convert("RGB")  # disk IO and decoding are outside the timed region
        prediction, elapsed = one(record, image)
        predictions.append(prediction)
        seconds.append(elapsed)
        if (index + 1) % 100 == 0:
            print(f"  inference {index + 1}/{len(records)}", flush=True)
    return predictions, {
        "images": len(records), "total_seconds": float(sum(seconds)),
        "mean_ms_per_image": 1000 * float(np.mean(seconds)),
        "median_ms_per_image": 1000 * float(np.median(seconds)),
        "fps": len(records) / sum(seconds), "batch_size": 1, "precision": "float32", "warmup_images": warmup,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "scope": "RGB resize + tensor/normalization + device transfer + forward + NMS + original-coordinate CPU output; excludes disk decode, model load and metrics",
        "cpu_threads": torch.get_num_threads(),
        "native_rocm_roi_align": config["model"] == "fasterrcnn" and native_rocm_roi_align_enabled(),
    }


def save_checkpoint(path, value):
    temporary = Path(path).with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def optimizer_for(model, lr):
    decayed, undecayed = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (undecayed if parameter.ndim <= 1 else decayed).append(parameter)
    return torch.optim.AdamW([{"params": decayed, "weight_decay": 5e-4},
                              {"params": undecayed, "weight_decay": 0.0}], lr=lr)


def train(args):
    device = select_device(args.device)
    seed_everything(args.seed, args.threads)
    run_name = args.name or f"{args.model}_{args.augmentation}_seed{args.seed}" + ("_smoke" if args.smoke else "")
    run_dir = Path(args.output).resolve() / run_name
    existing = run_dir / "config.json"
    if existing.exists() and not args.resume:
        raise FileExistsError(f"Run already exists: {run_dir}. Use --resume or a different --name.")
    if args.resume and not (run_dir / "last.pt").exists():
        raise FileNotFoundError(f"No last.pt to resume: {run_dir}")
    audit = dataset_audit(args.data_dir)
    # Smoke tests deliberately alter resolution, pretraining and sample counts and
    # are permanently labelled. They cannot be exported as formal experiments.
    config = {
        "model": args.model, "architecture": "YOLO11n" if args.model == "yolo" else "Faster R-CNN ResNet50-FPN",
        "augmentation": args.augmentation, "augmentation_definition": AUGMENTATIONS[args.augmentation],
        "seed": args.seed, "epochs": 1 if args.smoke else args.epochs,
        "image_size": 128 if args.smoke else args.image_size,
        "batch_size": 2 if args.smoke else args.batch_size,
        "workers": args.workers, "threads": args.threads,
        "learning_rate": args.lr if args.lr is not None else (1e-3 if args.model == "yolo" else 1e-4),
        "optimizer": "AdamW", "weight_decay_weights_only": 5e-4,
        "scheduler": "linear epoch warmup (up to 3 epochs), then cosine to 0.1 * lr",
        "pretrained": not (args.no_pretrained or args.smoke), "smoke": args.smoke,
        "limit_train": 4 if args.smoke else args.limit_train, "limit_val": 4 if args.smoke else args.limit_val,
        "prediction_floor": 0.001, "nms_iou": 0.6, "max_detections": 300,
        "selection_metric": "validation map50_95 (shared evaluator)",
        "data_dir": str(Path(args.data_dir).resolve()), "dataset_fingerprint": audit["fingerprint_sha256"],
        "run_name": run_name,
    }
    if args.resume:
        previous = read_json(existing)
        # Moving the dataset/output between machines is OK if its content matches.
        ignored = {"data_dir", "workers", "threads"}
        if {k: v for k, v in previous.items() if k not in ignored} != {k: v for k, v in config.items() if k not in ignored}:
            raise ValueError("Resume configuration differs from the saved experiment. Repeat the original options.")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(existing, config)
    write_json(run_dir / "dataset_audit.json", audit)
    env = environment()
    env.update({"device": str(device), "cuda_available": torch.cuda.is_available(),
                "torch_hip_build": torch.version.hip, "torch_cuda_build": torch.version.cuda,
                "pin_memory": pinned_memory_supported(device),
                "native_rocm_roi_align": args.model == "fasterrcnn" and native_rocm_roi_align_enabled(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"})
    if not args.resume:
        write_json(run_dir / "environment.json", env)
    else:
        write_json(run_dir / "resume_environment.json", env)
    train_records = subset(records_for_split(args.data_dir, "train"), config["limit_train"], args.seed)
    val_records = subset(records_for_split(args.data_dir, "val"), config["limit_val"], args.seed)
    write_json(run_dir / "split_ids.json", {"train": [r["image_id"] for r in train_records],
                                           "val": [r["image_id"] for r in val_records]})
    if not any(r["boxes"] for r in val_records):
        raise ValueError("Validation subset contains no birds. Increase --limit-val.")
    dataset = BirdDataset(train_records, config["image_size"], args.augmentation, args.seed)
    print(f"Run: {run_dir}\n{config['architecture']}, {args.augmentation}, {device}, "
          f"train={len(dataset)}, val={len(val_records)}, epochs={config['epochs']}, smoke={args.smoke}", flush=True)
    if device.type == "cpu" and not args.smoke:
        print("Full detector training on CPU can be slow. You can resume completed epochs or use a GPU.", flush=True)
    model = build_model(config, pretrained=config["pretrained"] and not args.resume).to(device)
    optimizer = optimizer_for(model, config["learning_rate"])
    start_epoch, history, best_metric = 0, [], -1.0
    if args.resume:
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best_metric = state["epoch"], state["best_metric"]
        history = [row for row in read_json(run_dir / "history.json") if row["epoch"] <= start_epoch]
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.set_rng_state(state["torch_state"].cpu())
        if device.type == "cuda" and state["cuda_states"] is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_states"]])
    write_json(run_dir / "status.json", {"status": "training", "completed_epochs": start_epoch})
    warmup_epochs = min(3, max(0, config["epochs"] - 1))
    for epoch in range(start_epoch, config["epochs"]):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, collate_fn=collate,
                            num_workers=args.workers, generator=generator, pin_memory=pinned_memory_supported(device))
        if epoch < warmup_epochs:
            multiplier = (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / max(1, config["epochs"] - warmup_epochs - 1)
            multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"] * multiplier
        model.train()
        synchronize(device)
        epoch_start = time.perf_counter()
        loss_sum, seen = 0.0, 0
        for batch_index, (images, targets) in enumerate(loader):
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = training_loss(model, args.model, images, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_index + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(images)
            seen += len(images)
            if batch_index == 0 or (batch_index + 1) % 25 == 0:
                print(f"  epoch {epoch + 1}/{config['epochs']} batch {batch_index + 1}/{len(loader)} "
                      f"loss={float(loss.detach()):.4f}", flush=True)
        synchronize(device)
        training_seconds = time.perf_counter() - epoch_start
        print(f"  training finished ({training_seconds:.1f}s); validating {len(val_records)} images...", flush=True)
        validation_start = time.perf_counter()
        predictions, timing = predict_records(model, config, val_records, device, warmup=1)
        validation_seconds = time.perf_counter() - validation_start
        print(f"  validation predictions finished ({validation_seconds:.1f}s); calculating AP...", flush=True)
        metric_start = time.perf_counter()
        metric = evaluate(val_records, predictions, include_groups=False)
        metric_seconds = time.perf_counter() - metric_start
        score = metric["map50_95"]
        row = {"epoch": epoch + 1, "loss": loss_sum / seen, "lr": optimizer.param_groups[0]["lr"],
               "val_map50": metric["map50"], "val_map50_95": score, "train_seconds": training_seconds,
               "validation_seconds": validation_seconds, "metric_seconds": metric_seconds,
               "epoch_wall_seconds": time.perf_counter() - epoch_start}
        history.append(row)
        print(f"  AP finished ({metric_seconds:.1f}s); saving checkpoints...", flush=True)
        checkpoint_start = time.perf_counter()
        if score > best_metric:
            best_metric = score
            save_checkpoint(run_dir / "best.pt", {"state_dict": model.state_dict(), "config": config, "epoch": epoch + 1})
            write_json(run_dir / "best_val_predictions.json", predictions)
            write_json(run_dir / "best_val_timing.json", timing)
        write_json(run_dir / "history.json", history)
        write_csv(run_dir / "history.csv", history)
        save_checkpoint(run_dir / "last.pt", {
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
            "epoch": epoch + 1, "best_metric": best_metric, "random_state": random.getstate(),
            "numpy_state": np.random.get_state(), "torch_state": torch.get_rng_state(),
            "cuda_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        })
        write_json(run_dir / "status.json", {"status": "training", "completed_epochs": epoch + 1})
        checkpoint_seconds = time.perf_counter() - checkpoint_start
        total_seconds = time.perf_counter() - epoch_start
        print(f"Epoch {epoch + 1}: val mAP50={metric['map50']:.4f}, mAP50:95={score:.4f}, "
              f"train={training_seconds:.1f}s, val={validation_seconds:.1f}s, "
              f"metrics={metric_seconds:.1f}s, save={checkpoint_seconds:.1f}s, total={total_seconds:.1f}s", flush=True)
    best_predictions = read_json(run_dir / "best_val_predictions.json")
    threshold = choose_threshold(val_records, best_predictions)
    write_json(run_dir / "operating_point.json", threshold)
    best_state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    summary = {
        "split": "val", "smoke": config["smoke"], "best_epoch": best_state["epoch"],
        "metrics": evaluate(val_records, best_predictions, threshold["best"]["threshold"]),
        "timing": read_json(run_dir / "best_val_timing.json"),
        "training_seconds": sum(row["train_seconds"] for row in history),
        "training_and_validation_seconds": sum(row["epoch_wall_seconds"] for row in history),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }
    write_json(run_dir / "val_results.json", summary)
    write_json(run_dir / "status.json", {"status": "completed", "completed_epochs": config["epochs"]})
    print(f"Completed. Best epoch={summary['best_epoch']}; validation threshold={threshold['best']['threshold']:.3f}", flush=True)
    return run_dir


def load_run(run_dir, requested_device, data_dir=None, threads=4):
    run_dir = Path(run_dir).resolve()
    config = read_json(run_dir / "config.json")
    if data_dir is not None:
        config["data_dir"] = str(Path(data_dir).resolve())
    device = select_device(requested_device)
    seed_everything(config["seed"], threads)
    model = build_model(config).to(device)
    state = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    return model, config, device, state["epoch"]


def evaluate_run(args):
    run_dir = Path(args.run_dir).resolve()
    status = read_json(run_dir / "status.json")
    if status["status"] != "completed":
        raise ValueError("Finish/resume training before final evaluation")
    if read_json(run_dir / "config.json")["smoke"] and args.split == "test":
        raise ValueError("Smoke checkpoints cannot be used for final test evaluation")
    model, config, device, epoch = load_run(run_dir, args.device, args.data_dir, args.threads)
    audit = dataset_audit(config["data_dir"])
    if audit["fingerprint_sha256"] != config["dataset_fingerprint"]:
        raise ValueError("Dataset bytes differ from the training dataset")
    records = records_for_split(config["data_dir"], args.split)
    if args.split == "val":
        ids = set(read_json(run_dir / "split_ids.json")["val"])
        records = [record for record in records if record["image_id"] in ids]
    threshold = read_json(run_dir / "operating_point.json")["best"]["threshold"]
    predictions, timing = predict_records(model, config, records, device)
    training = read_json(run_dir / "val_results.json")
    result = {"split": args.split, "smoke": config["smoke"], "best_epoch": epoch,
              "metrics": evaluate(records, predictions, threshold), "timing": timing,
              "training_seconds": training["training_seconds"],
              "training_and_validation_seconds": training["training_and_validation_seconds"],
              "parameter_count": training["parameter_count"], "trainable_parameter_count": training["trainable_parameter_count"]}
    write_json(run_dir / f"{args.split}_predictions.json", predictions)
    write_json(run_dir / f"{args.split}_results.json", result)
    from .visuals import prediction_examples
    prediction_examples(records, predictions, threshold, run_dir / f"{args.split}_examples", args.examples,
                        smoke=config["smoke"])
    print(f"{args.split}: mAP50={result['metrics']['map50']:.4f}, "
          f"mAP50:95={result['metrics']['map50_95']:.4f}, F1={result['metrics']['f1']:.4f}; "
          f"{timing['mean_ms_per_image']:.1f} ms/image. Results: {run_dir}", flush=True)
    return result


def predict_image(args):
    run_dir = Path(args.run_dir).resolve()
    model, config, device, _ = load_run(run_dir, args.device, threads=args.threads)
    image_path = Path(args.image).resolve()
    with Image.open(image_path) as image:
        width, height = image.size
    record = {"image_id": image_path.name, "path": str(image_path), "width": width, "height": height, "boxes": []}
    prediction, timing = predict_records(model, config, [record], device)
    threshold = read_json(run_dir / "operating_point.json")["best"]["threshold"]
    from .visuals import draw_prediction
    output = Path(args.output).resolve()
    draw_prediction(record, prediction[0], threshold, output, show_ground_truth=False, smoke=config["smoke"])
    write_json(output.with_suffix(".json"), {"prediction": prediction[0], "threshold": threshold, "timing": timing,
                                           "smoke": config["smoke"]})
    print(f"Saved {output}", flush=True)
