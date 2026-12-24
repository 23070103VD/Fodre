"""
Fair & Reproducible Training Pipeline for Fodre (INS3155 Computer Vision).

Key guarantees:
  - Uses identical fixed CSV split manifests (`data/splits/train.csv`, `data/splits/val.csv`).
  - Applies data augmentation ONLY on the training split.
  - Uses identical optimizer (AdamW), cosine LR schedule, label smoothing, input size (224x224),
    seed (42), and hardware across Model A (`resnet18`), Model B (`efficientnet_b0`), and
    Model C (`resnet18_cbam`).
  - Selects the best checkpoint strictly on the validation set (never touches test set).
  - Logs full training curves to JSON and generates publication-grade PNG charts.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.models import MODEL_SPECS, build_model, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FoodManifestDataset(Dataset):
    def __init__(self, csv_path: Path, class_to_idx: Dict[str, int], transform=None) -> None:
        self.samples: List[Tuple[Path, int, str]] = []
        self.transform = transform
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = PROJECT_ROOT / row["rel_path"]
                lbl_idx = class_to_idx[row["label"]]
                self.samples.append((img_path, lbl_idx, row["sample_id"]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, lbl_idx, sample_id = self.samples[idx]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if self.transform is not None:
                im = self.transform(im)
        return im, lbl_idx, sample_id


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.72, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    n = len(all_targets)
    acc = sum(int(p == t) for p, t in zip(all_preds, all_targets)) / max(n, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {
        "loss": total_loss / max(n, 1),
        "acc": acc,
        "macro_f1": macro_f1,
    }


def train_single_model(
    model_name: str,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    img_size: int = 224,
    seed: int = 42,
    num_workers: int = 2,
) -> Dict:
    seed_everything(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    with (SPLITS_DIR / "class_names.json").open("r", encoding="utf-8") as f:
        class_names: List[str] = json.load(f)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_tf, eval_tf = get_transforms(img_size=img_size)
    train_ds = FoodManifestDataset(SPLITS_DIR / "train.csv", class_to_idx, transform=train_tf)
    val_ds = FoodManifestDataset(SPLITS_DIR / "val.csv", class_to_idx, transform=eval_tf)

    pin_mem = torch.cuda.is_available()
    loader_kw = dict(num_workers=num_workers, pin_memory=pin_mem)
    if num_workers > 0:
        loader_kw["persistent_workers"] = True

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    model = build_model(model_name, num_classes=len(class_names), pretrained=True).to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"\n[Fodre Train] {MODEL_SPECS[model_name]['display_name']} | "
        f"Classes={len(class_names)} | Params={total_params/1e6:.2f}M | "
        f"Device={device_name} | Epochs={epochs} | Batch={batch_size}"
    )

    history: List[Dict] = []
    best_val_f1 = -1.0
    best_epoch = 0
    start_time = time.perf_counter()
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_metrics = evaluate_loader(model, val_loader, criterion, device, use_amp=use_amp)
        ep_time = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["acc"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "epoch_sec": round(ep_time, 2),
        }
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{epochs} ({ep_time:.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.1f}% | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']*100:.1f}% "
            f"val_F1={val_metrics['macro_f1']*100:.1f}%",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": img_size,
                    "best_epoch": best_epoch,
                    "best_val_acc": val_metrics["acc"],
                    "best_val_macro_f1": val_metrics["macro_f1"],
                    "total_params": total_params,
                    "config": {
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "seed": seed,
                        "optimizer": "AdamW",
                        "scheduler": "CosineAnnealingLR",
                        "label_smoothing": 0.1,
                        "device": device_name,
                    },
                },
                ckpt_path,
            )

    total_train_sec = time.perf_counter() - start_time
    result = {
        "model_name": model_name,
        "display_name": MODEL_SPECS[model_name]["display_name"],
        "num_classes": len(class_names),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "total_train_sec": round(total_train_sec, 2),
        "device": device_name,
        "checkpoint": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "history": history,
    }
    with (OUTPUTS_DIR / f"{model_name}_history.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def plot_training_curves(histories: Dict[str, Dict]) -> None:
    """Plot clean Red/Gold/Charcoal comparison curves for all trained models."""
    colors = {
        "resnet18": "#495057",
        "efficientnet_b0": "#F7B801",
        "resnet18_cbam": "#D62828",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    fig.patch.set_facecolor("#FFFDF9")

    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, linestyle="--", alpha=0.35, color="#D8C9B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for m_name, hdata in histories.items():
        epochs = [r["epoch"] for r in hdata["history"]]
        val_acc = [r["val_acc"] * 100 for r in hdata["history"]]
        val_loss = [r["val_loss"] for r in hdata["history"]]
        c = colors.get(m_name, "#D62828")
        lbl = MODEL_SPECS[m_name]["short_name"]
        axes[0].plot(epochs, val_acc, marker="o", linewidth=2.3, color=c, label=lbl)
        axes[1].plot(epochs, val_loss, marker="s", linewidth=2.3, color=c, label=lbl)

    axes[0].set_title("Validation Accuracy (%)", fontsize=12, fontweight="bold", color="#1F1A17")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=True, facecolor="#FFFDF9")

    axes[1].set_title("Validation Loss", fontsize=12, fontweight="bold", color="#1F1A17")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(frameon=True, facecolor="#FFFDF9")

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fodre food classification models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "efficientnet_b0", "resnet18_cbam"],
        choices=list(MODEL_SPECS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_histories: Dict[str, Dict] = {}
    for m_name in args.models:
        all_histories[m_name] = train_single_model(
            model_name=m_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            num_workers=args.num_workers,
        )

    plot_training_curves(all_histories)
    print(f"\n[Fodre Train] All models trained! Curves saved to {(OUTPUTS_DIR / 'training_curves.png').as_posix()}")


if __name__ == "__main__":
    main()
