# Fodre — AI Food Recognition & Culinary Assistant

> **INS3155 – Computer Vision Final Project** (VNU Hanoi – International School)
>
> **Brand Identity:** **Fodre** · Red (`#D62828`) · White (`#FFFFFF` / `#FFFDF9`) · Yellow (`#F7B801`)

**Fodre** is a complete deep learning Computer Vision system and Streamlit application that recognizes dishes from food photography and turns visual recognition into immediate real-world utility: **step-by-step recipes with dynamic serving scaling**, **reference nutrition estimation & daily meal logging**, **dietary & allergen filtering**, **Grad-CAM explainability**, and **smart cafeteria price preview**.

---

## 1. Dataset Provenance & Data Leakage Prevention

- **Dataset:** **Food-101** — Computer Vision Laboratory, **ETH Zurich**
- **Original Paper:** Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 – Mining Discriminative Components with Random Forests*. European Conference on Computer Vision (ECCV 2014).
- **Official Project Page:** https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
- **Authorized Mirrors Supported by `src/dataset.py`:**
  - Hugging Face (`ethz/food101`): https://huggingface.co/datasets/ethz/food101
  - Official ETH Zurich archive via `torchvision.datasets.Food101` (`--source ethz_tar`)
  - Kaggle Food-101 local folder (`--source kaggle --local-dir <path>`)

### Curated 12-Class Subset & Leakage Protocol
To enable fast, reproducible controlled benchmarking on a single GPU while covering diverse culinary categories and dietary/allergen profiles (including visually confusable pairs such as `pho` vs. `ramen` and `chocolate_cake` vs. `ice_cream`), Fodre uses a documented 12-class subset:

`caesar_salad`, `chocolate_cake`, `fried_rice`, `hamburger`, `ice_cream`, `pad_thai`, `pho`, `pizza`, `ramen`, `steak`, `sushi`, `tacos`.

**Leakage Prevention Guarantees (`src/dataset.py`):**
1. **Official split boundary preserved:** ETH Zurich's official `test` images are isolated strictly as the held-out test set and never enter training or validation.
2. **Deterministic stratified Train/Val split:** Official `train` images are split 80/20 into `train` and `val` with fixed `seed=42` *before* any augmentation.
3. **Cross-split duplicate audit:** Both exact cryptographic hashes (SHA-256) and perceptual difference hashes (64-bit dHash, Hamming distance ≤ 4) are checked across splits; any colliding training/validation samples are removed and logged in `data/splits/split_report.json`.
4. **Training-only augmentation:** RandomResizedCrop, RandomHorizontalFlip, RandomRotation, and ColorJitter are applied strictly to `train.csv`; `val.csv` and `test.csv` use deterministic Resize + CenterCrop.

---

## 2. Models & Controlled Architecture Improvement

All three models share the exact same split manifests (`data/splits/*.csv`), input resolution (`224×224`), optimizer (`AdamW`, `lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, label smoothing (`0.1`), random seed (`42`), and validation Macro-F1 checkpointing:

| Model | Role | Pretrained Weights | Architecture Notes |
|---|---|---|---|
| **Model A: `resnet18`** | Baseline | `TorchVision ResNet18_Weights.IMAGENET1K_V1` | Standard 18-layer residual CNN + Dropout(0.25) classifier head |
| **Model B: `efficientnet_b0`** | Lightweight Comparison | `TorchVision EfficientNet_B0_Weights.IMAGENET1K_V1` | Compound-scaled MBConv backbone (~4.0M params) |
| **Model C: `resnet18_cbam`** | **Architecture Improvement (+Bonus)** | `TorchVision ResNet18_Weights.IMAGENET1K_V1` + custom CBAM & GeM | Injects **CBAM (Channel + Spatial Attention)** after `layer3` (256ch) & `layer4` (512ch) with residual gating + learnable **Generalized Mean (GeM) Pooling** to focus on foreground food textures over background plates/tables |

---

## 3. Project Structure

```text
Fodre/
├── app.py                      # Fodre Streamlit UI (Red-White-Yellow theme)
├── requirements.txt            # Python dependency versions
├── README.md                   # Documentation & reproduction commands
├── .streamlit/
│   └── config.toml             # Fodre Red-White-Yellow Streamlit theme config
├── data/
│   ├── food_database.json      # Verified recipes, nutrition, dietary & allergen data
│   ├── samples/                # 12 real held-out ETH Zurich test images for demo
│   ├── splits/                 # Fixed train.csv, val.csv, test.csv, split_report.json
│   └── fodre.db                # SQLite scan history & daily nutrition meal log
├── models/                     # Best validation checkpoints (*.pt)
├── outputs/                    # benchmark_results.json, training_curves.png, cm_*.png
└── src/
    ├── dataset.py              # ETH Zurich / Hugging Face / Kaggle loader + leakage audit
    ├── models.py               # ResNet-18, EfficientNet-B0, ResNet-18 + CBAM + GeM
    ├── train.py                # Reproducible multi-model training script
    ├── evaluate.py             # Held-out test evaluation, latency & qualitative error analysis
    ├── gradcam.py              # Warm Red-Yellow Grad-CAM explainability engine
    ├── predict.py              # Live inference, input validation & OOD confidence alerts
    ├── storage.py              # SQLite persistence for scans & meal logs
    └── ui_theme.py             # Fodre SVG brand logo & custom CSS design system
```

---

## 4. Setup & Reproduction Commands

### Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Install CUDA PyTorch (if NVIDIA GPU is available):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Step 1 — Prepare ETH Zurich Food-101 Curated Subset & Leakage Audit
```bash
# Default fast streaming from official ETH Zurich mirror on Hugging Face:
python src/dataset.py --source huggingface --train-pool 200 --test-per-class 50 --val-ratio 0.2 --seed 42

# Or use official ETH Zurich tarball via torchvision:
# python src/dataset.py --source ethz_tar --train-pool 200 --test-per-class 50

# Or use an existing Kaggle Food-101 folder:
# python src/dataset.py --source kaggle --local-dir /path/to/food-101 --train-pool 200 --test-per-class 50
```

### Step 2 — Train All 3 Models Under Controlled Conditions
```bash
python src/train.py --models resnet18 efficientnet_b0 resnet18_cbam --epochs 8 --batch-size 32 --lr 3e-4 --seed 42
```

### Step 3 — Evaluate All Models on the Held-Out Test Set
```bash
python src/evaluate.py --models resnet18 efficientnet_b0 resnet18_cbam
```

### Step 4 — Launch the Fodre Streamlit Application
```bash
streamlit run app.py
```

---

## 5. Safety & Academic Disclosures

- **Nutrition & Allergen Safety:** Food photos cannot determine exact weight, hidden oils, sauces, or cross-contamination. All nutrition values are reference estimates per standard serving, and dietary/allergen labels are advisory only—users must verify with the kitchen or restaurant.
- **Pretrained Weights & External Code:** Standard backbone architectures (`ResNet-18`, `EfficientNet-B0`) and `IMAGENET1K_V1` weights are loaded from official `torchvision.models`. CBAM follows Woo et al. (ECCV 2018) and GeM pooling follows Radenović et al. (TPAMI 2019).
