"""
Live Inference Engine for Fodre (PyTorch + Grad-CAM + OOD Confidence Warning).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from src.gradcam import GradCAM, overlay_gradcam
from src.models import MODEL_SPECS, build_model
from src.train import get_transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def validate_uploaded_image(file_obj) -> Tuple[Optional[Image.Image], Optional[str]]:
    """
    Validate an uploaded file or path. Rejects corrupted files, non-images,
    tiny icons (<32x32), or near-blank/solid images with helpful user messages.
    """
    try:
        img = Image.open(file_obj)
        img.load()
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Uploaded file is not a valid image (JPG/PNG/WEBP). Details: {exc}"

    w, h = img.size
    if w < 32 or h < 32:
        return None, f"Image is too small ({w}×{h} px). Please upload a clear food photo of at least 128×128 px."

    arr = np.asarray(img, dtype=np.float32)
    if float(arr.std()) < 4.0:
        return None, "Image appears blank or nearly solid-colored — not enough visual detail to recognize a dish."

    return img, None


class FodrePredictor:
    """Loads a trained Fodre checkpoint and serves live predictions + Grad-CAM."""

    def __init__(self, model_name: str, ckpt_path: Optional[Path] = None) -> None:
        self.model_name = model_name
        self.ckpt_path = ckpt_path or (MODELS_DIR / f"{model_name}_best.pt")
        if not self.ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found for '{model_name}' at {self.ckpt_path}. "
                f"Please run `python -m src.train` first."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.class_names: List[str] = ckpt["class_names"]
        self.img_size: int = ckpt.get("img_size", 224)
        self.total_params: int = ckpt.get("total_params", 0)

        self.model = build_model(model_name, num_classes=len(self.class_names), pretrained=False).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        _, self.transform = get_transforms(img_size=self.img_size)

    def predict(
        self,
        image: Image.Image,
        top_k: int = 3,
        confidence_threshold: float = 0.55,
        with_gradcam: bool = False,
    ) -> Dict:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs_np = probs.cpu().numpy()
        k = min(top_k, len(self.class_names))
        top_indices = np.argsort(probs_np)[::-1][:k]

        top_predictions = [
            {
                "rank": rank + 1,
                "label": self.class_names[int(idx)],
                "confidence": float(probs_np[int(idx)]),
            }
            for rank, idx in enumerate(top_indices)
        ]

        top1_idx = int(top_indices[0])
        top1_conf = float(probs_np[top1_idx])
        # Normalized Shannon entropy in [0, 1] as an extra OOD uncertainty signal
        entropy = -float(np.sum(probs_np * np.log(np.clip(probs_np, 1e-12, 1.0))))
        norm_entropy = entropy / max(math.log(len(self.class_names)), 1e-8)

        entropy_limit = 0.72 if len(self.class_names) > 25 else 0.65
        is_uncertain = (top1_conf < confidence_threshold) or (norm_entropy > entropy_limit)

        gradcam_img = None
        if with_gradcam:
            cam_engine = GradCAM(self.model, self.model_name)
            try:
                with torch.enable_grad():
                    cam_map = cam_engine.generate(tensor.clone().requires_grad_(True), class_idx=top1_idx)
                gradcam_img = overlay_gradcam(image, cam_map, alpha=0.48)
            finally:
                cam_engine.close()

        return {
            "model_name": self.model_name,
            "display_name": MODEL_SPECS[self.model_name]["display_name"],
            "short_name": MODEL_SPECS[self.model_name]["short_name"],
            "device": self.device_label,
            "latency_ms": round(latency_ms, 2),
            "top_predictions": top_predictions,
            "top1_label": top_predictions[0]["label"],
            "top1_confidence": top1_conf,
            "normalized_entropy": round(norm_entropy, 3),
            "is_uncertain": is_uncertain,
            "confidence_threshold": confidence_threshold,
            "gradcam_image": gradcam_img,
        }


def list_available_models() -> List[str]:
    """Return model names that have trained checkpoints ready on disk."""
    available = []
    for name in MODEL_SPECS.keys():
        if (MODELS_DIR / f"{name}_best.pt").exists():
            available.append(name)
    return available
