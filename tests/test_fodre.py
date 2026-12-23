"""Automated smoke tests for Fodre models, Grad-CAM, input validation, and storage."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.gradcam import GradCAM, overlay_gradcam
from src.models import MODEL_SPECS, build_model, count_parameters
from src.predict import validate_uploaded_image
from src.storage import FodreStorage


def test_models_and_gradcam() -> None:
    dummy = torch.randn(1, 3, 224, 224)
    pil_dummy = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

    for name in MODEL_SPECS:
        model = build_model(name, num_classes=12, pretrained=False)
        model.eval()
        total, trainable = count_parameters(model)
        assert total > 1_000_000 and total == trainable
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (1, 12), f"{name} bad shape: {out.shape}"

        cam_engine = GradCAM(model, name)
        try:
            cam = cam_engine.generate(dummy.clone().requires_grad_(True), class_idx=0)
            assert cam.shape == (224, 224)
            blended = overlay_gradcam(pil_dummy, cam)
            assert blended.size == (224, 224)
        finally:
            cam_engine.close()
        print(f"  [PASS] {name}: params={total/1e6:.2f}M, forward + Grad-CAM OK")


def test_input_validation() -> None:
    # 1. Corrupt bytes
    img, err = validate_uploaded_image(io.BytesIO(b"not an image"))
    assert img is None and err is not None

    # 2. Tiny image
    buf_tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 50, 50)).save(buf_tiny, format="PNG")
    buf_tiny.seek(0)
    img, err = validate_uploaded_image(buf_tiny)
    assert img is None and err is not None

    # 3. Blank solid image
    buf_blank = io.BytesIO()
    Image.new("RGB", (256, 256), (255, 255, 255)).save(buf_blank, format="PNG")
    buf_blank.seek(0)
    img, err = validate_uploaded_image(buf_blank)
    assert img is None and err is not None

    # 4. Valid noisy food-like image
    buf_ok = io.BytesIO()
    arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(arr).save(buf_ok, format="JPEG")
    buf_ok.seek(0)
    img, err = validate_uploaded_image(buf_ok)
    assert img is not None and err is None
    print("  [PASS] Input validation (corrupt, tiny, blank, valid) OK")


def test_storage() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = FodreStorage(Path(td) / "test.db")
        db.add_scan("sample.jpg", "resnet18_cbam", "pho", 0.94, 8.2, False)
        scans = db.get_scans()
        assert len(scans) == 1 and scans[0]["predicted_label"] == "pho"

        db.add_meal_log(
            "Bữa trưa",
            "pho",
            "Phở Bò Việt Nam",
            1.5,
            {"calories_kcal": 430, "carbs_g": 54, "protein_g": 29, "fat_g": 10, "sugar_g": 5, "sodium_mg": 1220},
        )
        totals = db.get_daily_totals()
        assert totals["calories"] == 645.0 and totals["meals_count"] == 1
        print("  [PASS] SQLite scan history & daily nutrition tracker OK")


if __name__ == "__main__":
    print("[Fodre Tests] Running smoke suite...")
    test_models_and_gradcam()
    test_input_validation()
    test_storage()
    print("[Fodre Tests] All tests passed!")
