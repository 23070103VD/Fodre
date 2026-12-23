"""
Model Architectures for Fodre (INS3155 Computer Vision Final Project).

Implements 3 models for fair controlled comparison + architecture improvement (+15 bonus):
  1. Model A (Baseline):       `resnet18`       — TorchVision ResNet-18 (ImageNet-1K pretrained)
  2. Model B (Comparison):     `efficientnet_b0` — TorchVision EfficientNet-B0 (ImageNet-1K pretrained)
  3. Model C (Improvement):    `resnet18_cbam`  — ResNet-18 + CBAM (Channel & Spatial Attention)
                                                  after Stage 3 & Stage 4 + Learnable GeM Pooling

Architecture Improvement Motivation (Model C vs. Model A):
  Food images exhibit high intra-class variance (plating, angles, lighting) and distracting
  backgrounds (tables, plates, utensils). Integrating CBAM (Woo et al., ECCV 2018) at the
  high-level semantic stages (layer3: 256ch, layer4: 512ch) adaptively reweights discriminative
  texture/ingredient channels and localizes the food region spatially, while replacing standard
  Global Average Pooling with learnable Generalized Mean (GeM) Pooling emphasizes high-activation
  food components (e.g., broth, noodles, toppings) over uniform background pixels.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ChannelAttention(nn.Module):
    """CBAM Channel Attention Module using shared MLP over AvgPool and MaxPool descriptors."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention Module focusing on salient foreground food regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_map, max_map], dim=1)
        scale = torch.sigmoid(self.conv(concat))
        return x * scale


class CBAMBlock(nn.Module):
    """Sequential Channel + Spatial Attention (Woo et al., ECCV 2018) with residual gating."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction=reduction)
        self.spatial_att = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.channel_att(x)
        out = self.spatial_att(out)
        return out + x  # residual skip preserves pretrained feature stability


class GeM2d(nn.Module):
    """Learnable Generalized Mean (GeM) Pooling (Radenovic et al., TPAMI 2019)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, min=1.0, max=6.0)
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(p),
            kernel_size=(x.size(-2), x.size(-1)),
        ).pow(1.0 / p)


class FodreResNet18CBAM(nn.Module):
    """
    Model C (Architecture Improvement):
    ResNet-18 backbone + CBAM attention blocks after layer3 (256ch) & layer4 (512ch)
    + Learnable GeM Pooling + Regularized Classifier Head.
    """

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.cbam3 = CBAMBlock(256, reduction=16, spatial_kernel=7)
        self.layer4 = backbone.layer4
        self.cbam4 = CBAMBlock(512, reduction=16, spatial_kernel=7)
        self.gem_pool = GeM2d(p=3.0)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        x = self.gem_pool(x)
        return self.head(x)


MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "resnet18": {
        "display_name": "Model A: ResNet-18 (Baseline)",
        "short_name": "ResNet-18",
        "role": "Baseline CNN",
        "pretrained_source": "TorchVision ResNet18_Weights.IMAGENET1K_V1",
        "description": "Kiến trúc Residual Network 18 lớp chuẩn (He et al., CVPR 2016) làm mốc cơ sở.",
    },
    "efficientnet_b0": {
        "display_name": "Model B: EfficientNet-B0 (Comparison)",
        "short_name": "EfficientNet-B0",
        "role": "Lightweight Comparison",
        "pretrained_source": "TorchVision EfficientNet_B0_Weights.IMAGENET1K_V1",
        "description": "Kiến trúc MBConv tối ưu tỉ lệ chiều sâu/rộng/độ phân giải (Tan & Le, ICML 2019), ít tham số hơn.",
    },
    "resnet18_cbam": {
        "display_name": "Model C: ResNet-18 + CBAM + GeM (Improved)",
        "short_name": "ResNet-18 + CBAM",
        "role": "Architecture Improvement (+CBAM & GeM)",
        "pretrained_source": "TorchVision ResNet18_Weights.IMAGENET1K_V1 + CBAM + GeM",
        "description": "Cải tiến từ ResNet-18 với khối chú ý kênh/không gian CBAM sau Stage 3 & 4 kết hợp GeM Pooling để tập trung vào vùng món ăn.",
    },
}


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Factory creating one of the three Fodre architectures."""
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, num_classes),
        )
        return net

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Sequential(
            nn.Dropout(p=0.25, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return net

    if model_name == "resnet18_cbam":
        return FodreResNet18CBAM(num_classes=num_classes, pretrained=pretrained, dropout=0.25)

    raise ValueError(f"Unknown model_name='{model_name}'. Expected one of {list(MODEL_SPECS.keys())}")


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final spatial convolutional module for Grad-CAM visualization."""
    if model_name == "resnet18":
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    if model_name == "resnet18_cbam":
        return model.cbam4
    raise ValueError(f"Unsupported model_name for Grad-CAM: {model_name}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
