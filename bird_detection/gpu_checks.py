"""Check GPU operators and both detector training paths before a formal run.

Uses synthetic images and random weights; outputs are compatibility checks,
not accuracy estimates or performance comparisons.
"""

import gc
import tempfile
from pathlib import Path

import torch

from .engine import seed_everything, select_device, synchronize
from .models import build_model, native_rocm_roi_align_enabled, native_roi_align_dispatch, predict_tensor, training_loss
from .utils import environment, write_json


def run_checks(args):
    report = {"purpose": "synthetic compatibility check only; not accuracy results", "environment": environment()}
    try:
        device = select_device(args.device)
        if args.expect_rocm and not torch.version.hip:
            raise RuntimeError("This is not a ROCm PyTorch build. Install requirements-rocm.txt in the WSL virtual environment.")
        if args.expect_rocm and device.type != "cuda":
            raise RuntimeError("--expect-rocm requires a working GPU; use --device cuda")
        seed_everything(42, 2)
        report.update({"device": str(device), "hip_version": torch.version.hip,
                       "native_rocm_roi_align": native_rocm_roi_align_enabled(),
                       "cuda_build": torch.version.cuda,
                       "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU CHECK ONLY"})
        print(f"Checking {report['device_name']}; HIP={torch.version.hip}", flush=True)
        from torchvision.ops import nms, roi_align

        print("Checking NMS on the selected device...", flush=True)
        boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.], [20., 20., 30., 30.]], device=device)
        scores = torch.tensor([0.9, 0.8, 0.7], device=device)
        keep = nms(boxes, scores, 0.5)
        if keep.cpu().tolist() != [0, 2]:
            raise RuntimeError("NMS returned unexpected results")
        report["nms"] = "OK"

        print("Checking RoIAlign forward/backward...", flush=True)
        features = torch.rand(1, 8, 16, 16, device=device, requires_grad=True)
        regions = [torch.tensor([[1., 1., 12., 12.]], device=device)]
        with native_roi_align_dispatch(native_rocm_roi_align_enabled()):
            pooled = roi_align(features, regions, output_size=(3, 3), sampling_ratio=2, aligned=True)
        pooled.square().mean().backward()
        if features.grad is None or not torch.isfinite(features.grad).all():
            raise RuntimeError("RoIAlign gradients are missing or non-finite")
        report["roi_align_forward_backward"] = "OK"
        del features, regions, pooled, boxes, scores, keep

        report["models"] = {}
        for name in ["yolo", "fasterrcnn"]:
            print(f"Checking {name}: forward, loss, backward, optimizer, inference and checkpoint...", flush=True)
            config = {"model": name, "image_size": args.image_size, "prediction_floor": 0.001,
                      "nms_iou": 0.6, "max_detections": 300, "smoke": True}
            model = build_model(config, pretrained=False).to(device)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
            model.train()
            images = [torch.rand(3, args.image_size, args.image_size, device=device) for _ in range(2)]
            # Positive and background-only samples must both work.
            targets = [
                {"boxes": torch.tensor([[20., 20., 50., 55.]], device=device),
                 "labels": torch.ones(1, dtype=torch.int64, device=device)},
                {"boxes": torch.empty((0, 4), device=device),
                 "labels": torch.empty((0,), dtype=torch.int64, device=device)},
            ]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = training_loss(model, name, images, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name}: non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            loss_value = float(loss.detach())
            model.eval()
            with torch.inference_mode():
                predicted_boxes, predicted_scores = predict_tensor(model, name, images[0], config)
            if not torch.isfinite(predicted_boxes).all() or not torch.isfinite(predicted_scores).all():
                raise RuntimeError(f"{name}: non-finite inference output")
            output_dir = Path(args.output).resolve().parent
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="gpu_check_", dir=output_dir) as temporary:
                checkpoint = Path(temporary) / "state.pt"
                torch.save(model.state_dict(), checkpoint)
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(loaded)
            synchronize(device)
            report["models"][name] = {"status": "OK", "synthetic_loss": loss_value,
                                      "predictions": len(predicted_scores)}
            del model, optimizer, images, targets, loss, loaded, predicted_boxes, predicted_scores
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["status"] = "passed"
        write_json(args.output, report)
        print(f"All checks passed. Saved {args.output}", flush=True)
        return report
    except Exception as error:
        report.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        write_json(args.output, report)
        raise
