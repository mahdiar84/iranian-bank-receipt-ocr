"""
Bootstrap labeling for fine-tuning.

If your train/val/test folders only have images (no ground-truth text
yet), this script runs the *current* baseline OCR pipeline over every
image and writes a CSV where a human only has to CORRECT mistakes
instead of typing every receipt from scratch. This is the standard
"pre-label with your weakest model, then human-correct" workflow and
it's much faster than labeling from zero.

Output CSV columns:
    image_path, predicted_text, corrected_text, bank_name, amount,
    currency, date, tracking_number, needs_review

- `corrected_text` starts out identical to `predicted_text` - edit the
  wrong ones, leave the rest.
- `needs_review` is auto-set to 1 whenever average OCR confidence was
  low, so your reviewers can filter/sort by it.

Usage:
    python scripts/prepare_labels.py --input-dir data/clean_dataset/train --output labels/train_labels.csv
    python scripts/prepare_labels.py --input-dir data/clean_dataset/val   --output labels/val_labels.csv
    python scripts/prepare_labels.py --input-dir data/clean_dataset/test  --output labels/test_labels.csv
"""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOW_CONFIDENCE_THRESHOLD = 0.70


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap labels for a folder of receipt images.")
    parser.add_argument("--input-dir", required=True, help="Folder of images (e.g. clean_dataset/train)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    images = collect_images(input_dir)
    if not images:
        raise ValueError(f"No images found under {input_dir}")

    pipeline = OCRPipeline()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for image_path in tqdm(images, desc="Pre-labeling"):
        try:
            result = pipeline.process_receipt(str(image_path))
            fields = result["fields"]
            rows.append({
                "image_path": str(image_path),
                "predicted_text": result["normalized_text"].replace("\n", " | "),
                "corrected_text": result["normalized_text"].replace("\n", " | "),
                "bank_name": fields["bank_name"]["value"] or "",
                "amount": fields["amount"]["value"] or "",
                "currency": fields["currency"]["value"] or "",
                "date": fields["date"]["value"] or "",
                "tracking_number": fields["tracking_number"]["value"] or "",
                "needs_review": 1 if result["average_confidence"] < LOW_CONFIDENCE_THRESHOLD else 0,
            })
        except Exception as e:
            rows.append({
                "image_path": str(image_path),
                "predicted_text": "",
                "corrected_text": "",
                "bank_name": "",
                "amount": "",
                "currency": "",
                "date": "",
                "tracking_number": "",
                "needs_review": 1,
                "error": str(e),
            })

    fieldnames = ["image_path", "predicted_text", "corrected_text", "bank_name",
                  "amount", "currency", "date", "tracking_number", "needs_review", "error"]
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row.setdefault("error", "")
            writer.writerow(row)

    flagged = sum(1 for r in rows if r["needs_review"] == 1)
    print(f"[OK] Wrote {len(rows)} rows to {output_path}")
    print(f"[INFO] {flagged} rows flagged needs_review=1 (low OCR confidence) - check these first.")
    print("[NEXT] Open the CSV in Excel/Sheets, fix 'corrected_text' and the field columns, save, "
          "then run scripts/build_paddleocr_labels.py on the corrected file.")


if __name__ == "__main__":
    main()
