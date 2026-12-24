"""
Held-Out Test-Set Evaluation & Benchmarking Pipeline for Fodre (INS3155).

Evaluates all trained checkpoints strictly on `data/splits/test.csv` under identical
conditions, supporting both compact subsets and the full 101-class ETH Zurich Food-101 set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.models import MODEL_SPECS, build_model, count_parameters
from src.train import FoodManifestDataset, get_transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@torch.no_grad()
def measure_latency_ms(
    model: torch.nn.Module,
    device: torch.device,
    img_size: int = 224,
    warmup: int = 15,
    runs: int = 60,
) -> float:
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / runs, 2)


def save_confusion_matrix_png(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    dest: Path,
) -> None:
    n_cls = len(class_names)
    if n_cls <= 25:
        fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=150)
        fig.patch.set_facecolor("#FFFDF9")
        pretty = [c.replace("_", " ").title() for c in class_names]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlOrRd",
            xticklabels=pretty,
            yticklabels=pretty,
            cbar=True,
            linewidths=0.4,
            linecolor="#F4E9D8",
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", color="#1F1A17", pad=14)
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
        plt.xticks(rotation=40, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
    else:
        # 2-panel visualization for 101-class Food-101:
        # Left: Full 101x101 normalized matrix; Right: Top-15 most error-prone classes annotated
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums
        off_diag_errors = cm.sum(axis=1) - np.diag(cm)
        top_err_idx = np.argsort(off_diag_errors)[::-1][:15]
        sub_cm = cm[np.ix_(top_err_idx, top_err_idx)]
        sub_labels = [class_names[i].replace("_", " ").title() for i in top_err_idx]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.15]})
        fig.patch.set_facecolor("#FFFDF9")

        sns.heatmap(cm_norm, cmap="YlOrRd", cbar=True, xticklabels=False, yticklabels=False, ax=ax1)
        ax1.set_title(f"Full {n_cls}×{n_cls} Normalized Matrix", fontsize=12, fontweight="bold", color="#1F1A17")
        ax1.set_xlabel("Predicted Class Index (0–100)", fontsize=10, fontweight="bold")
        ax1.set_ylabel("True Class Index (0–100)", fontsize=10, fontweight="bold")

        sns.heatmap(
            sub_cm,
            annot=True,
            fmt="d",
            cmap="YlOrRd",
            xticklabels=sub_labels,
            yticklabels=sub_labels,
            cbar=True,
            linewidths=0.4,
            linecolor="#F4E9D8",
            ax=ax2,
        )
        ax2.set_title("Top-15 Most Error-Prone Classes (Counts)", fontsize=12, fontweight="bold", color="#1F1A17")
        ax2.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
        ax2.set_ylabel("True Label", fontsize=10, fontweight="bold")
        plt.setp(ax2.get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
        plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=8.5)
        fig.suptitle(title, fontsize=14, fontweight="bold", color="#1F1A17", y=1.01)

    plt.tight_layout()
    plt.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(model_name: str, batch_size: int = 64) -> Dict:
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    class_names: List[str] = ckpt["class_names"]
    img_size: int = ckpt.get("img_size", 224)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    _, eval_tf = get_transforms(img_size=img_size)
    test_ds = FoodManifestDataset(SPLITS_DIR / "test.csv", class_to_idx, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_model(model_name, num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    total_params, _ = count_parameters(model)
    disk_mb = ckpt_path.stat().st_size / (1024 * 1024)

    all_targets: List[int] = []
    all_preds: List[int] = []
    top3_hits = 0
    top5_hits = 0
    misclassified: List[Dict] = []
    sample_idx = 0

    for images, targets, sample_ids in test_loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu()
        k_top = min(5, len(class_names))
        topk_vals, topk_idx = probs.topk(k_top, dim=1)
        preds = topk_idx[:, 0]

        for i in range(images.size(0)):
            t = int(targets[i].item())
            p = int(preds[i].item())
            all_targets.append(t)
            all_preds.append(p)
            if t in topk_idx[i, : min(3, k_top)].tolist():
                top3_hits += 1
            if t in topk_idx[i, :k_top].tolist():
                top5_hits += 1
            if p != t:
                img_abs_path = test_ds.samples[sample_idx][0]
                misclassified.append(
                    {
                        "sample_id": sample_ids[i],
                        "rel_path": img_abs_path.relative_to(PROJECT_ROOT).as_posix(),
                        "true_label": class_names[t],
                        "pred_label": class_names[p],
                        "pred_confidence": round(float(topk_vals[i, 0].item()), 4),
                        "true_prob": round(float(probs[i, t].item()), 4),
                    }
                )
            sample_idx += 1

    n_test = len(all_targets)
    acc = sum(int(a == b) for a, b in zip(all_targets, all_preds)) / max(n_test, 1)
    top3_acc = top3_hits / max(n_test, 1)
    top5_acc = top5_hits / max(n_test, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_targets, all_preds, average="weighted", zero_division=0))

    cls_report = classification_report(
        all_targets,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_targets, all_preds)
    cm_path = OUTPUTS_DIR / f"cm_{model_name}.png"
    save_confusion_matrix_png(
        cm,
        class_names,
        title=f"Confusion Matrix — {MODEL_SPECS[model_name]['display_name']}",
        dest=cm_path,
    )

    latency_device_ms = measure_latency_ms(model, device=device, img_size=img_size)
    model_cpu = model.to(torch.device("cpu"))
    latency_cpu_ms = measure_latency_ms(model_cpu, device=torch.device("cpu"), img_size=img_size, warmup=5, runs=20)

    misclassified.sort(key=lambda x: x["pred_confidence"], reverse=True)

    pair_errors = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pair_errors.append(
                    {
                        "true": class_names[i],
                        "predicted": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    pair_errors.sort(key=lambda x: x["count"], reverse=True)

    per_class = {
        c: {
            "precision": round(cls_report[c]["precision"], 4),
            "recall": round(cls_report[c]["recall"], 4),
            "f1": round(cls_report[c]["f1-score"], 4),
            "support": int(cls_report[c]["support"]),
        }
        for c in class_names
    }

    hist_path = OUTPUTS_DIR / f"{model_name}_history.json"
    train_sec = None
    if hist_path.exists():
        with hist_path.open("r", encoding="utf-8") as f:
            train_sec = json.load(f).get("total_train_sec")

    return {
        "model_name": model_name,
        "display_name": MODEL_SPECS[model_name]["display_name"],
        "short_name": MODEL_SPECS[model_name]["short_name"],
        "role": MODEL_SPECS[model_name]["role"],
        "pretrained_source": MODEL_SPECS[model_name]["pretrained_source"],
        "num_classes": len(class_names),
        "num_test_samples": n_test,
        "test_acc": round(acc, 4),
        "top3_acc": round(top3_acc, 4),
        "top5_acc": round(top5_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "params_m": round(total_params / 1e6, 2),
        "total_params": total_params,
        "checkpoint_mb": round(disk_mb, 2),
        "latency_ms": latency_device_ms,
        "latency_device": device_name,
        "latency_cpu_ms": latency_cpu_ms,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_macro_f1": round(float(ckpt.get("best_val_macro_f1", 0.0)), 4),
        "train_sec": train_sec,
        "confusion_matrix_png": cm_path.relative_to(PROJECT_ROOT).as_posix(),
        "per_class": per_class,
        "top_confused_pairs": pair_errors[:12],
        "hardest_misclassified": misclassified[:12],
        "training_config": ckpt.get("config", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained Fodre models on held-out test set.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "efficientnet_b0", "resnet18_cbam"],
        choices=list(MODEL_SPECS.keys()),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with (SPLITS_DIR / "class_names.json").open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    results = {}
    for m_name in args.models:
        if not (MODELS_DIR / f"{m_name}_best.pt").exists():
            print(f"[Fodre Eval] Skipping {m_name} (checkpoint not found)")
            continue
        print(f"[Fodre Eval] Evaluating {m_name} on held-out test set ({len(class_names)} classes)...")
        res = evaluate_checkpoint(m_name, batch_size=args.batch_size)
        results[m_name] = res
        print(
            f"  -> Test Acc={res['test_acc']*100:.2f}% | Macro-F1={res['macro_f1']*100:.2f}% | "
            f"Top-3={res['top3_acc']*100:.2f}% | Top-5={res['top5_acc']*100:.2f}% | "
            f"Params={res['params_m']}M | Latency={res['latency_ms']} ms ({res['latency_device']}) / {res['latency_cpu_ms']} ms (CPU)"
        )

    payload = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": f"Food-101 (ETH Zurich, Bossard et al., ECCV 2014) — Full {len(class_names)}-Class Held-Out Test Split",
        "num_classes": len(class_names),
        "class_names": class_names,
        "models": results,
    }
    out_file = OUTPUTS_DIR / "benchmark_results.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Fodre Eval] Saved held-out benchmark report to {out_file.as_posix()}")


if __name__ == "__main__":
    main()
