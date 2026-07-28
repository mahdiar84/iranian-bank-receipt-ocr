"""
Two jobs in one script:

1. `split` - turn a flat folder of images into train/val/test folders
   with a given ratio (use this if your dataset isn't pre-split).

2. `verify` - check an EXISTING train/val/test structure (like the one
   in your screenshot) for the #1 silent killer of OCR fine-tuning
   results: the same receipt (or a near-duplicate photo of it) showing
   up in both train and test. This reuses the duplicate engine's
   hashing so "verify" catches near-duplicates, not just exact copies.

Usage:
    # Split a flat folder 80/10/10
    python scripts/split_dataset.py split --input-dir data/raw --output-dir data/clean_dataset \
        --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 42

    # Check your existing clean_dataset/{train,val,test} for leakage
    python scripts/split_dataset.py verify --dataset-dir data/clean_dataset
"""

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.duplicate.hashing import sha256_file, dhash, hamming_distance

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
NEAR_DUP_HAMMING_THRESHOLD = 8  # out of 256 bits for hash_size=16; lower = stricter


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def cmd_split(args):
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    images = collect_images(input_dir)
    if not images:
        raise ValueError(f"No images found under {input_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(images)

    n = len(images)
    n_train = int(n * ratios["train"])
    n_val = int(n * ratios["val"])

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split_name, split_images in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for img in split_images:
            shutil.copy2(img, split_dir / img.name)
        print(f"[OK] {split_name}: {len(split_images)} images -> {split_dir}")

    print(f"[DONE] {n} images split -> train={n_train}, val={n_val}, test={n - n_train - n_val}")


def cmd_verify(args):
    dataset_dir = Path(args.dataset_dir)
    split_names = ["train", "val", "test"]
    split_dirs = {name: dataset_dir / name for name in split_names}

    for name, d in split_dirs.items():
        if not d.exists():
            raise FileNotFoundError(f"Expected split folder not found: {d}")

    # Build hash index per split
    records = []  # (split, path, sha256, phash)
    for split_name, split_dir in split_dirs.items():
        for img_path in collect_images(split_dir):
            records.append((split_name, img_path, sha256_file(img_path), dhash(img_path)))

    counts = defaultdict(int)
    for split_name, *_ in records:
        counts[split_name] += 1
    print("[INFO] Split sizes:", dict(counts))

    exact_leaks = []
    near_leaks = []

    for i in range(len(records)):
        split_a, path_a, sha_a, ph_a = records[i]
        for j in range(i + 1, len(records)):
            split_b, path_b, sha_b, ph_b = records[j]
            if split_a == split_b:
                continue  # only care about cross-split leakage

            if sha_a == sha_b:
                exact_leaks.append((split_a, path_a, split_b, path_b))
                continue

            dist = hamming_distance(ph_a, ph_b)
            if dist <= NEAR_DUP_HAMMING_THRESHOLD:
                near_leaks.append((split_a, path_a, split_b, path_b, dist))

    print(f"\n[RESULT] Exact duplicate files across splits: {len(exact_leaks)}")
    for split_a, path_a, split_b, path_b in exact_leaks[:20]:
        print(f"  EXACT  {split_a}:{path_a.name}  ==  {split_b}:{path_b.name}")

    print(f"\n[RESULT] Near-duplicate images across splits (Hamming <= {NEAR_DUP_HAMMING_THRESHOLD}): {len(near_leaks)}")
    for split_a, path_a, split_b, path_b, dist in near_leaks[:20]:
        print(f"  NEAR   {split_a}:{path_a.name}  ~~  {split_b}:{path_b.name}  (distance={dist})")

    if exact_leaks or near_leaks:
        print("\n[ACTION] Remove or move the duplicated files so no receipt appears in more than one split - "
              "leakage silently inflates your fine-tuning eval numbers.")
    else:
        print("\n[OK] No leakage detected between train/val/test.")


def main():
    parser = argparse.ArgumentParser(description="Split or verify a receipt image dataset.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split", help="Split a flat folder into train/val/test")
    p_split.add_argument("--input-dir", required=True)
    p_split.add_argument("--output-dir", required=True)
    p_split.add_argument("--train-ratio", type=float, default=0.8)
    p_split.add_argument("--val-ratio", type=float, default=0.1)
    p_split.add_argument("--test-ratio", type=float, default=0.1)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.set_defaults(func=cmd_split)

    p_verify = sub.add_parser("verify", help="Check an existing train/val/test split for leakage")
    p_verify.add_argument("--dataset-dir", required=True, help="Folder containing train/val/test subfolders")
    p_verify.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
