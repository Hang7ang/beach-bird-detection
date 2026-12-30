"""Thin adapters around upstream model architectures and loss functions.

The experiment owns its data loader, augmentation, optimizer, training loop,
checkpoint selection and evaluation. Ultralytics' Trainer is deliberately not
used, so there are no implicit Mosaic/HSV/Albumentations transformations.
"""

from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def native_rocm_roi_align_enabled():
    return bool(torch.version.hip) and os.environ.get("BIRD_ROCM_NATIVE_ROI_ALIGN") == "1"


@contextmanager
def native_roi_align_dispatch(enabled):
    """Avoid TorchVision's lazy torch.compile RoIAlign branch for this call only.

    Native GPU backward may use atomic additions and is not bitwise deterministic.
    The experiment's warn-only deterministic setting is restored before backward.
    This context is used by a single training thread, not concurrent model calls.
    """
    if not enabled:
        yield
        return
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


class NativeRoIAlignPool(torch.nn.Module):
    """Parameter-free wrapper: retains checkpoint state_dict keys and RoI settings."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, features, boxes, image_shapes):
        with native_roi_align_dispatch(True):
            return self.pool(features, boxes, image_shapes)


def build_model(config, pretrained=False):
    if config["model"] == "yolo":
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import DEFAULT_CFG_DICT

        if ultralytics.__version__ != "8.3.221":
            raise RuntimeError("This adapter requires ultralytics==8.3.221. Use requirements-rocm.txt on AMD WSL, or requirements.txt on CPU/NVIDIA.")
        model = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
        if pretrained:
            # First use downloads the official checkpoint; later runs reuse TORCH_HOME.
            import os
            weights = Path(os.environ["TORCH_HOME"]) / "yolo11n.pt"
            weights.parent.mkdir(parents=True, exist_ok=True)
            model.load(YOLO(str(weights)).model, verbose=False)
        model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        model.names = {0: "bird"}
        return model

    if config["model"] != "fasterrcnn":
        raise ValueError(f"Unknown model: {config['model']}")
    from torchvision.models.detection import FasterRCNN, FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops import FrozenBatchNorm2d

    # Explicit FrozenBatchNorm construction also reconstructs checkpoints offline,
    # without accidentally changing the normalization layers at evaluation time.
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None,
                                  norm_layer=FrozenBatchNorm2d, trainable_layers=3)
    options = {}
    if config.get("smoke"):
        options = {"rpn_pre_nms_top_n_train": 200, "rpn_pre_nms_top_n_test": 100,
                   "rpn_post_nms_top_n_train": 100, "rpn_post_nms_top_n_test": 100}
    model = FasterRCNN(backbone, num_classes=91, min_size=config["image_size"], max_size=config["image_size"],
                       box_score_thresh=config["prediction_floor"], box_nms_thresh=config["nms_iou"],
                       box_detections_per_img=config["max_detections"], **options)
    if pretrained:
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        model.load_state_dict(weights.get_state_dict(progress=True, check_hash=True))
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)  # background=0, bird=1
    if native_rocm_roi_align_enabled():
        model.roi_heads.box_roi_pool = NativeRoIAlignPool(model.roi_heads.box_roi_pool)
        print("ROCm recovery: native RoIAlign enabled; automatic RoIAlign compilation bypassed.", flush=True)
    return model


def training_loss(model, model_name, images, targets):
    if model_name == "fasterrcnn":
        losses = model(images, targets)
        return sum(losses.values()), {key: float(value.detach()) for key, value in losses.items()}
    device = images[0].device
    size = images[0].shape[-1]
    box_parts, index_parts = [], []
    for index, target in enumerate(targets):
        boxes = target["boxes"]
        centres = (boxes[:, :2] + boxes[:, 2:]) / (2 * size)
        dimensions = (boxes[:, 2:] - boxes[:, :2]) / size
        box_parts.append(torch.cat([centres, dimensions], dim=1))
        index_parts.append(torch.full((len(boxes),), index, dtype=torch.float32, device=device))
    boxes = torch.cat(box_parts)
    batch = {"img": torch.stack(images), "bboxes": boxes,
             "batch_idx": torch.cat(index_parts), "cls": torch.zeros((len(boxes), 1), device=device)}
    loss_vector, components = model(batch)
    # Upstream loss is batch-summed. Normalize to per-image loss for this AdamW loop.
    loss = loss_vector.sum() / len(images)
    return loss, {key: float(value) for key, value in zip(["box", "cls", "dfl"], components.detach())}


def predict_tensor(model, model_name, image, config):
    if model_name == "fasterrcnn":
        result = model([image])[0]
        keep = result["labels"] == 1
        return result["boxes"][keep], result["scores"][keep]
    from ultralytics.utils.nms import non_max_suppression

    raw = model(image.unsqueeze(0))
    result = non_max_suppression(raw, conf_thres=config["prediction_floor"], iou_thres=config["nms_iou"],
                                nc=1, max_det=config["max_detections"], max_time_img=10.0)[0]
    return result[:, :4], result[:, 4]


def to_original(boxes, scores, record, config):
    boxes = boxes.detach().float().cpu().numpy().reshape(-1, 4)
    scores = scores.detach().float().cpu().numpy().reshape(-1)
    boxes *= np.array([record["width"], record["height"]] * 2) / config["image_size"]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, record["width"])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, record["height"])
    valid = ((boxes[:, 2:] - boxes[:, :2]) > 0).all(1) & (scores >= config["prediction_floor"])
    boxes, scores = boxes[valid], scores[valid]
    order = np.argsort(-scores, kind="stable")[:config["max_detections"]]
    return {"image_id": record["image_id"], "boxes": boxes[order].tolist(), "scores": scores[order].tolist()}
