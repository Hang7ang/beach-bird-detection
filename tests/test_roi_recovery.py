"""Native RoIAlign recovery must preserve checkpoint keys and global settings."""

import os
import unittest
from unittest.mock import patch

import torch

from bird_detection.models import build_model, native_roi_align_dispatch


class NativeRoIAlignRecoveryTests(unittest.TestCase):
    def test_dispatch_restores_determinism_even_on_exception(self):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with native_roi_align_dispatch(True):
                    self.assertFalse(torch.are_deterministic_algorithms_enabled())
                    raise RuntimeError("synthetic failure")
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    def test_wrapper_loads_existing_checkpoint_and_matches_cpu_outputs_gradients(self):
        from torchvision.ops import MultiScaleRoIAlign
        from bird_detection.models import NativeRoIAlignPool

        config = {"model": "fasterrcnn", "image_size": 128, "prediction_floor": 0.001,
                  "nms_iou": 0.6, "max_detections": 300, "smoke": True}
        with patch.dict(os.environ, {"BIRD_ROCM_NATIVE_ROI_ALIGN": "0"}):
            model = build_model(config, pretrained=False)
        state = model.state_dict()
        model.roi_heads.box_roi_pool = NativeRoIAlignPool(model.roi_heads.box_roi_pool)
        self.assertEqual(list(state), list(model.state_dict()))
        model.load_state_dict(state, strict=True)

        first = torch.rand(1, 8, 16, 16, requires_grad=True)
        second = first.detach().clone().requires_grad_()
        boxes = [torch.tensor([[4., 4., 40., 40.], [8., 12., 56., 52.]])]
        plain_pool = MultiScaleRoIAlign(["0"], 3, 2)
        wrapped_pool = NativeRoIAlignPool(MultiScaleRoIAlign(["0"], 3, 2))
        expected = plain_pool({"0": first}, boxes, [(64, 64)])
        actual = wrapped_pool({"0": second}, boxes, [(64, 64)])
        torch.testing.assert_close(actual, expected)
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(first.grad, second.grad)


if __name__ == "__main__":
    unittest.main()
