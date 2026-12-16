"""Faster R-CNN ResNet-50 FPN cho hai lớp nền (0) và người (1)."""

from pathlib import Path

import torch
from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "faster_rcnn_pennfudan.pth"


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    """Khởi tạo từ COCO để huấn luyện như trong Colab."""
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    return model


def load_model(path, device):
    """Nạp trực tiếp state_dict của nhóm, không tải lại trọng số COCO."""
    path = Path(path)
    with path.open("rb") as file:
        if file.read(50).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError("Chưa tải trọng số. Hãy chạy git lfs pull trong thư mục dự án.")
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None)
    # COCO_V1 của TorchVision dùng FrozenBatchNorm2d với eps=0.
    for layer in backbone.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    model = FasterRCNN(backbone, num_classes=2)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
