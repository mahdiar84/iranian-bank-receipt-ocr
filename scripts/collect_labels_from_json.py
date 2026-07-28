"""
Collects the per-image label JSON files (after you've corrected the
"ground_truth" block and set "status": "labeled") into a single CSV,
in the format scripts/evaluate_ocr.py reads.

Only rows with status "labeled" (or "verified") are included by
default, so you can run this partway through labeling and evaluate on
whatever's done so far.

Usage:
    python scripts/collect_labels_from_json.py --input-dir data/clean_dataset/test --output labels/test_labels.csv
"""

import argparse
import csv
import json
from pathlib import Path

FIELD_NAMES = ["bank_name", "amount", "currency", "date", "tracking_number"]
ACCEPTED_STATUSES = {"labeled", "verified"}


def find_image_for_json(json_path: Path) -> Path | None:
    """Reverse of populate_labels_json.py's matching: receipt_001.json ->
    receipt_001.<ext>, or strip a trailing .json for the .jpg.json convention."""
    stem = json_path.stem
    if Path(stem).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        direct_candidate = json_path.with_suffix("")
        if direct_candidate.exists():
            return direct_candidate
        stem = Path(stem).stem
    for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"]:
        candidate = json_path.parent / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description="Collect labeled per-image JSONs into an evaluate_ocr.py CSV.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-unlabeled", action="store_true",
                         help="Include rows still marked needs_labeling (mostly for coverage checks, "
                              "not real evaluation)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    json_files = sorted(input_dir.rglob("*.json"))
    if not json_files:
        raise ValueError(f"No JSON label files found under {input_dir}")

    rows = []
    skipped_unlabeled = 0
    skipped_no_image = 0
    skipped_bad_json = 0

    for json_path in json_files:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            skipped_bad_json += 1
            continue

        status = data.get("status")
        if not args.include_unlabeled and status not in ACCEPTED_STATUSES:
            skipped_unlabeled += 1
            continue

        image_path = find_image_for_json(json_path)
        if image_path is None:
            skipped_no_image += 1
            continue

        gt = data.get("ground_truth", {})
        rows.append({
            "image_path": str(image_path),
            "corrected_text": (gt.get("text") or "").replace("\n", " | "),
            "bank_name": gt.get("bank_name") or "",
            "amount": gt.get("amount") or "",
            "currency": gt.get("currency") or "",
            "date": gt.get("date") or "",
            "tracking_number": gt.get("tracking_number") or "",
        })

    if not rows:
        raise ValueError(
            f"No labeled rows found under {input_dir}. Have you set \"status\": \"labeled\" on any "
            f"JSON files yet? (found {len(json_files)} JSON files, {skipped_unlabeled} still unlabeled)"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "corrected_text", *FIELD_NAMES])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Wrote {len(rows)} labeled rows to {output_path}")
    print(f"[INFO] Skipped: {skipped_unlabeled} not yet labeled, {skipped_no_image} missing matching image, "
          f"{skipped_bad_json} unreadable JSON.")


if __name__ == "__main__":
    main()
