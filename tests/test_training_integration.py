"""Training/resume/final-evaluation integration check on SYNTHETIC data only.

Proves that restoring after an interrupted epoch boundary produces the same
next-epoch weights as uninterrupted training. Also exercises empty training
labels and the held-out evaluation command without touching the real test set.
"""

import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import bird_detection.__main__  # initializes local cache directories
from bird_detection import engine
from bird_detection.utils import PROJECT_DIR, read_json


class TrainingIntegrationTests(unittest.TestCase):
    def test_rocm_wsl_uses_pageable_host_memory(self):
        with patch.object(torch.version, "hip", "7.2.1"), patch.object(engine.platform, "release", return_value="6.6.87.2-microsoft-standard-WSL2"):
            self.assertFalse(engine.pinned_memory_supported(torch.device("cuda")))
            self.assertFalse(engine.pinned_memory_supported(torch.device("cpu")))
        with patch.object(torch.version, "hip", "7.2.1"), patch.object(engine.platform, "release", return_value="6.8.0-generic"):
            self.assertTrue(engine.pinned_memory_supported(torch.device("cuda")))
        with patch.object(torch.version, "hip", None), patch.object(engine.platform, "release", return_value="6.6-microsoft-standard-WSL2"):
            self.assertTrue(engine.pinned_memory_supported(torch.device("cuda")))

    def test_fasterrcnn_can_train_on_background_only_image(self):
        from bird_detection.models import build_model, predict_tensor, training_loss

        engine.seed_everything(17, 2)
        config = {"model": "fasterrcnn", "image_size": 128, "prediction_floor": 0.001,
                  "nms_iou": 0.6, "max_detections": 300, "smoke": True}
        model = build_model(config, pretrained=False)
        model.train()
        image = torch.rand(3, 128, 128)
        target = {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.int64)}
        loss, _ = training_loss(model, "fasterrcnn", [image], [target])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        model.eval()
        with torch.inference_mode():
            boxes, scores = predict_tensor(model, "fasterrcnn", image, config)
        self.assertLessEqual(len(boxes), 300)
        self.assertEqual(len(boxes), len(scores))
        self.assertTrue(torch.isfinite(boxes).all())

    def test_resume_matches_uninterrupted_and_synthetic_test_evaluation(self):
        # Import before setting training seeds so module initialization is identical.
        import ultralytics  # noqa: F401

        temp_root = PROJECT_DIR / "outputs"
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="synthetic_integration_", dir=temp_root) as temporary:
            root = Path(temporary)
            data = root / "data"
            rng = np.random.default_rng(90210)
            for split in ["train", "val", "test"]:
                (data / "images" / split).mkdir(parents=True)
                (data / "labels" / split).mkdir(parents=True)
                for index in range(4):
                    array = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
                    name = f"{split}_{index}"
                    Image.fromarray(array).save(data / "images" / split / (name + ".png"))
                    text = "0 0.5 0.5 0.25 0.25\n" if index % 2 else ""
                    (data / "labels" / split / (name + ".txt")).write_text(text)
            args = argparse.Namespace(
                device="cpu", seed=17, threads=2, name="continuous", output=root / "experiments",
                resume=False, data_dir=data, model="yolo", augmentation="A2", epochs=2,
                image_size=128, batch_size=2, workers=0, lr=None, no_pretrained=True, smoke=False,
                limit_train=None, limit_val=None,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                continuous = engine.train(args)
                args.name = "interrupted"
                original = engine.save_checkpoint

                def interrupt_after_checkpoint(path, state):
                    original(path, state)
                    if Path(path).name == "last.pt" and state["epoch"] == 1:
                        raise KeyboardInterrupt

                with patch.object(engine, "save_checkpoint", side_effect=interrupt_after_checkpoint):
                    with self.assertRaises(KeyboardInterrupt):
                        engine.train(args)
                args.resume = True
                restored = engine.train(args)
                first = torch.load(continuous / "last.pt", map_location="cpu", weights_only=False)
                second = torch.load(restored / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(first["epoch"], 2)
                self.assertEqual(second["epoch"], 2)
                for name, value in first["state_dict"].items():
                    torch.testing.assert_close(value, second["state_dict"][name], rtol=0, atol=0)
                self.assertEqual(read_json(continuous / "best_val_predictions.json"),
                                 read_json(restored / "best_val_predictions.json"))
                evaluation_args = argparse.Namespace(run_dir=restored, device="cpu", data_dir=data,
                                                      threads=2, split="test", examples=2)
                result = engine.evaluate_run(evaluation_args)
                self.assertEqual(result["split"], "test")
                self.assertEqual(result["metrics"]["images"], 4)
                self.assertTrue((restored / "test_examples" / "selection.json").exists())
                self.assertEqual(result["metrics"]["confidence_threshold"],
                                 read_json(restored / "operating_point.json")["best"]["threshold"])


if __name__ == "__main__":
    unittest.main()
