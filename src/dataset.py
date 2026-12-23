"""
ETH Zurich Food-101 Dataset Preparation & Leakage Prevention Module (INS3155).

Dataset Citation:
    Bossard, L., Guillaumin, M., & Van Gool, L. (2014).
    Food-101 -- Mining Discriminative Components with Random Forests.
    European Conference on Computer Vision (ECCV 2014).
    Official Page: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
    Hugging Face Mirror (ETH Zurich official): https://huggingface.co/datasets/ethz/food101

Supports 3 dataset sources:
    1. 'huggingface' (default): Streams official `ethz/food101` directly, saving only
       the selected classes while strictly preserving the official train / test split.
    2. 'ethz_tar': Downloads the full Food-101 archive via torchvision.datasets.Food101.
    3. 'kaggle': Loads an already-downloaded Kaggle Food-101 folder containing
       `images/` and `meta/train.txt`, `meta/test.txt`.

Data Leakage Prevention Guarantees:
    - Official test images are NEVER mixed into train or validation.
    - Official train images are split deterministically (stratified, fixed seed) into
      train and validation sets BEFORE any data augmentation.
    - Cross-split exact (SHA-256) and perceptual (64-bit dHash) duplicate checks are
      executed; any train/val image colliding with the held-out test set is removed
      and logged in `data/splits/split_report.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "food101_subset"
SPLITS_DIR = DATA_DIR / "splits"
SAMPLES_DIR = DATA_DIR / "samples"

DEFAULT_CLASSES: List[str] = [
    "caesar_salad",
    "chocolate_cake",
    "fried_rice",
    "hamburger",
    "ice_cream",
    "pad_thai",
    "pho",
    "pizza",
    "ramen",
    "steak",
    "sushi",
    "tacos",
]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _save_pil_rgb(img: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(dest, format="JPEG", quality=92)


def prepare_from_huggingface(
    target_classes: Sequence[str],
    train_pool_per_class: int = 250,
    test_per_class: int = 60,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Download curated subset from Hugging Face `ethz/food101` (official ETH Zurich splits).
    Note: On HF `ethz/food101`, the two splits are named `train` (750/class, official train.txt)
    and `validation` (250/class, official test.txt). We preserve this boundary strictly!
    """
    from datasets import load_dataset

    target_set = set(target_classes)
    train_records: List[Dict] = []
    test_records: List[Dict] = []

    def _collect(hf_split: str, out_split_name: str, per_class_limit: int) -> List[Dict]:
        print(f"[Fodre Dataset] Streaming ethz/food101 split='{hf_split}' for {len(target_classes)} classes...")
        ds = load_dataset("ethz/food101", split=hf_split, streaming=True)
        label_names: List[str] = ds.features["label"].names
        target_label_ids = {label_names.index(c): c for c in target_classes if c in label_names}
        missing = [c for c in target_classes if c not in label_names]
        if missing:
            raise ValueError(f"Classes not found in ethz/food101: {missing}")

        counts = {c: 0 for c in target_classes}
        records: List[Dict] = []
        total_needed = len(target_classes) * per_class_limit

        pbar = tqdm(total=total_needed, desc=f"Downloading {out_split_name}", unit="img")
        for idx, item in enumerate(ds):
            lbl_id = item["label"]
            if lbl_id not in target_label_ids:
                continue
            cls_name = target_label_ids[lbl_id]
            if counts[cls_name] >= per_class_limit:
                continue

            sample_id = f"{out_split_name}_{cls_name}_{counts[cls_name]:04d}"
            rel_path = Path("data") / "food101_subset" / out_split_name / cls_name / f"{sample_id}.jpg"
            abs_path = PROJECT_ROOT / rel_path
            if not abs_path.exists():
                _save_pil_rgb(item["image"], abs_path)

            records.append(
                {
                    "sample_id": sample_id,
                    "label": cls_name,
                    "rel_path": rel_path.as_posix(),
                    "official_split": out_split_name,
                    "source_index": idx,
                }
            )
            counts[cls_name] += 1
            pbar.update(1)

            if all(v >= per_class_limit for v in counts.values()):
                break
        pbar.close()
        return records

    train_records = _collect("train", "official_train", train_pool_per_class)
    test_records = _collect("validation", "official_test", test_per_class)
    return train_records, test_records


def prepare_from_local_food101(
    food101_root: Path,
    target_classes: Sequence[str],
    train_pool_per_class: int = 250,
    test_per_class: int = 60,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load from official ETH Zurich tarball or Kaggle Food-101 directory structure:
        <food101_root>/images/<class>/<id>.jpg
        <food101_root>/meta/train.txt
        <food101_root>/meta/test.txt
    """
    images_root = food101_root / "images"
    meta_root = food101_root / "meta"
    if not images_root.exists() or not meta_root.exists():
        raise FileNotFoundError(
            f"Expected Food-101 structure under {food101_root} (missing 'images/' or 'meta/')."
        )

    rng = random.Random(seed)
    target_set = set(target_classes)

    def _load_meta_split(meta_file: Path, out_split_name: str, limit: int) -> List[Dict]:
        by_class: Dict[str, List[str]] = defaultdict(list)
        with meta_file.open("r", encoding="utf-8") as f:
            for line in f:
                entry = line.strip()
                if not entry or "/" not in entry:
                    continue
                cls_name, img_stem = entry.split("/", 1)
                if cls_name in target_set:
                    by_class[cls_name].append(img_stem)

        records: List[Dict] = []
        for cls_name in target_classes:
            stems = sorted(by_class[cls_name])
            rng.shuffle(stems)
            selected = stems[:limit]
            for i, stem in enumerate(selected):
                src_path = images_root / cls_name / f"{stem}.jpg"
                if not src_path.exists():
                    continue
                sample_id = f"{out_split_name}_{cls_name}_{stem}"
                rel_path = Path("data") / "food101_subset" / out_split_name / cls_name / f"{stem}.jpg"
                abs_path = PROJECT_ROOT / rel_path
                if not abs_path.exists():
                    with Image.open(src_path) as im:
                        _save_pil_rgb(im, abs_path)
                records.append(
                    {
                        "sample_id": sample_id,
                        "label": cls_name,
                        "rel_path": rel_path.as_posix(),
                        "official_split": out_split_name,
                        "source_index": i,
                    }
                )
        return records

    train_records = _load_meta_split(meta_root / "train.txt", "official_train", train_pool_per_class)
    test_records = _load_meta_split(meta_root / "test.txt", "official_test", test_per_class)
    return train_records, test_records


def audit_and_build_splits(
    train_pool: List[Dict],
    test_records: List[Dict],
    target_classes: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 42,
    dhash_threshold: int = 4,
) -> Dict:
    """
    Perform cross-split exact & perceptual duplicate auditing, split official train
    deterministically into train/val, save CSV manifests, and export demo sample images.
    """
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Hash held-out test set first (protected ground truth)
    test_sha = set()
    test_dhashes: List[int] = []
    clean_test: List[Dict] = []
    seen_test_sha = set()

    for rec in tqdm(test_records, desc="Auditing test hashes", unit="img"):
        p = PROJECT_ROOT / rec["rel_path"]
        sha = compute_sha256(p)
        if sha in seen_test_sha:
            continue
        seen_test_sha.add(sha)
        with Image.open(p) as im:
            dh = compute_dhash(im)
        rec["sha256"] = sha
        rec["dhash"] = str(dh)
        test_sha.add(sha)
        test_dhashes.append(dh)
        clean_test.append(rec)

    # 2. Audit train_pool against test set + internal exact duplicates
    exact_cross_dups = 0
    near_cross_dups = 0
    internal_train_dups = 0
    seen_train_sha = set()
    clean_train_pool: List[Dict] = []

    for rec in tqdm(train_pool, desc="Auditing train/test leakage", unit="img"):
        p = PROJECT_ROOT / rec["rel_path"]
        sha = compute_sha256(p)
        if sha in test_sha:
            exact_cross_dups += 1
            continue
        if sha in seen_train_sha:
            internal_train_dups += 1
            continue
        with Image.open(p) as im:
            dh = compute_dhash(im)
        if any(hamming_distance(dh, t_dh) <= dhash_threshold for t_dh in test_dhashes):
            near_cross_dups += 1
            continue
        seen_train_sha.add(sha)
        rec["sha256"] = sha
        rec["dhash"] = str(dh)
        clean_train_pool.append(rec)

    # 3. Deterministic stratified train/val split
    rng = random.Random(seed)
    by_cls: Dict[str, List[Dict]] = defaultdict(list)
    for rec in clean_train_pool:
        by_cls[rec["label"]].append(rec)

    train_split: List[Dict] = []
    val_split: List[Dict] = []
    class_counts: Dict[str, Dict[str, int]] = {}

    test_by_cls: Dict[str, List[Dict]] = defaultdict(list)
    for rec in clean_test:
        test_by_cls[rec["label"]].append(rec)

    sorted_classes = sorted(target_classes)
    for cls_name in sorted_classes:
        items = sorted(by_cls[cls_name], key=lambda x: x["sample_id"])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_items = items[:n_val]
        train_items = items[n_val:]
        for r in train_items:
            r["split"] = "train"
        for r in val_items:
            r["split"] = "val"
        train_split.extend(train_items)
        val_split.extend(val_items)
        class_counts[cls_name] = {
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_by_cls[cls_name]),
        }

    for r in clean_test:
        r["split"] = "test"

    # 4. Save manifests
    fieldnames = ["sample_id", "label", "split", "official_split", "rel_path", "sha256", "dhash"]

    def _write_csv(path: Path, rows: List[Dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row[k] for k in fieldnames})

    _write_csv(SPLITS_DIR / "train.csv", train_split)
    _write_csv(SPLITS_DIR / "val.csv", val_split)
    _write_csv(SPLITS_DIR / "test.csv", clean_test)

    with (SPLITS_DIR / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump(sorted_classes, f, indent=2)

    # 5. Export 1 real held-out test image per class into data/samples/ for Streamlit demo
    sample_manifest = []
    for cls_name in sorted_classes:
        cls_test_imgs = test_by_cls[cls_name]
        if not cls_test_imgs:
            continue
        chosen = cls_test_imgs[0]
        src = PROJECT_ROOT / chosen["rel_path"]
        dst = SAMPLES_DIR / f"{cls_name}.jpg"
        with Image.open(src) as im:
            _save_pil_rgb(im, dst)
        sample_manifest.append(
            {
                "label": cls_name,
                "sample_id": chosen["sample_id"],
                "file": f"data/samples/{cls_name}.jpg",
            }
        )

    report = {
        "dataset": "Food-101 (ETH Zurich Computer Vision Laboratory)",
        "citation": "Bossard et al., ECCV 2014",
        "official_url": "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/",
        "seed": seed,
        "val_ratio_of_official_train": val_ratio,
        "num_classes": len(sorted_classes),
        "classes": sorted_classes,
        "totals": {
            "train": len(train_split),
            "val": len(val_split),
            "test": len(clean_test),
            "grand_total": len(train_split) + len(val_split) + len(clean_test),
        },
        "leakage_audit": {
            "official_test_isolated": True,
            "exact_cross_split_duplicates_removed": exact_cross_dups,
            "near_cross_split_duplicates_removed": near_cross_dups,
            "dhash_hamming_threshold": dhash_threshold,
            "internal_train_duplicates_removed": internal_train_dups,
            "cross_split_sha256_overlap_after_cleaning": len(
                {r["sha256"] for r in train_split + val_split} & {r["sha256"] for r in clean_test}
            ),
        },
        "per_class_counts": class_counts,
        "demo_samples": sample_manifest,
    }

    with (SPLITS_DIR / "split_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[Fodre Dataset] Ready! Train={len(train_split)}, Val={len(val_split)}, "
        f"Test={len(clean_test)} | Cross-split duplicates removed: exact={exact_cross_dups}, near={near_cross_dups}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ETH Zurich Food-101 curated subset for Fodre.")
    parser.add_argument(
        "--source",
        choices=["huggingface", "ethz_tar", "kaggle"],
        default="huggingface",
        help="Dataset source: 'huggingface' (fast streaming of ethz/food101), 'ethz_tar' (torchvision), or 'kaggle' (local folder).",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default="",
        help="Path to local Food-101 root (required for --source kaggle, optional cache dir for ethz_tar).",
    )
    parser.add_argument("--train-pool", type=int, default=250, help="Official train images per class (split 80/20 into train/val).")
    parser.add_argument("--test-per-class", type=int, default=60, help="Official test images per class.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of official train pool used for validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splits.")
    args = parser.parse_args()

    if args.source == "huggingface":
        train_pool, test_records = prepare_from_huggingface(
            DEFAULT_CLASSES,
            train_pool_per_class=args.train_pool,
            test_per_class=args.test_per_class,
            seed=args.seed,
        )
    elif args.source == "ethz_tar":
        from torchvision.datasets import Food101

        dl_root = Path(args.local_dir) if args.local_dir else (DATA_DIR / "raw_food101")
        Food101(root=str(dl_root), split="train", download=True)
        train_pool, test_records = prepare_from_local_food101(
            dl_root / "food-101",
            DEFAULT_CLASSES,
            train_pool_per_class=args.train_pool,
            test_per_class=args.test_per_class,
            seed=args.seed,
        )
    else:
        if not args.local_dir:
            raise ValueError("--local-dir is required when --source kaggle is used.")
        train_pool, test_records = prepare_from_local_food101(
            Path(args.local_dir),
            DEFAULT_CLASSES,
            train_pool_per_class=args.train_pool,
            test_per_class=args.test_per_class,
            seed=args.seed,
        )

    audit_and_build_splits(
        train_pool=train_pool,
        test_records=test_records,
        target_classes=DEFAULT_CLASSES,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
