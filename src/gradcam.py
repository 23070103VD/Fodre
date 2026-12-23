"""
Grad-CAM Visual Explainability Engine for Fodre.

Produces an attention overlay in Fodre's signature warm Red-Yellow heatmap palette
showing which regions of the dish image drove the model's top prediction.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.models import get_gradcam_target_layer


class GradCAM:
    def __init__(self, model: nn.Module, model_name: str) -> None:
        self.model = model
        self.target_layer = get_gradcam_target_layer(model, model_name)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute normalized [0, 1] Grad-CAM heatmap for `class_idx`."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[0, class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def overlay_gradcam(
    orig_image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """
    Blend a [0, 1] Grad-CAM heatmap onto the original PIL image using a warm
    dark-transparent -> golden-yellow -> crimson-red colormap matching Fodre's branding.
    """
    rgb = orig_image.convert("RGB")
    w, h = rgb.size
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Custom warm culinary colormap: low=cool dark, mid=yellow (#F7B801), high=red (#D62828)
    r = np.clip(heat * 2.0, 0.0, 1.0) * 255.0
    g = np.clip(np.where(heat < 0.55, heat * 1.8, (1.0 - heat) * 2.1), 0.0, 1.0) * 215.0
    b = np.clip((1.0 - heat * 2.2), 0.0, 1.0) * 45.0
    heatmap_rgb = np.stack([r, g, b], axis=-1).astype(np.float32)

    base = np.asarray(rgb, dtype=np.float32)
    # Modulate blending weight by heatmap intensity so background stays clean & crisp
    weight = (alpha * np.clip((heat - 0.15) / 0.85, 0.0, 1.0))[..., None]
    blended = base * (1.0 - weight) + heatmap_rgb * weight
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
