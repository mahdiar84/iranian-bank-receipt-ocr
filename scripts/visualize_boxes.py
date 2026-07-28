"""
Overlays every detected text box on the receipt image and saves it next
to the JSON output. Use this when a field is null/wrong and you can't
tell from the JSON alone whether:

  (a) PaddleOCR's DETECTOR missed that region entirely (no box drawn
      over it at all - the fix is preprocessing/detection, not
      field_extractor.py), or
  (b) it WAS detected but read/labeled wrong (a box IS drawn there,
      the text inside it is just garbled or misfiled - the fix is
      preprocessing quality or fine-tuning recognition).

Boxes are color-coded by confidence: green (>=0.8), yellow (0.5-0.8),
red (<0.5), so low-confidence regions jump out immediately.

Usage:
    python scripts/visualize_boxes.py --image data/clean_dataset/test/receipt_1025.jpg
    # -> outputs/debug/receipt_1025_boxes.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.preprocessing.image_preprocessor import ImagePreprocessor
from app.ocr.paddle_ocr_engine import PaddleOCREngine


def confidence_color(conf: float) -> tuple[int, int, int]:
    """BGR (OpenCV order)."""
    if conf >= 0.8:
        return (0, 200, 0)     # green
    if conf >= 0.5:
        return (0, 200, 255)   # yellow/orange
    return (0, 0, 255)         # red


def main():
    parser = argparse.ArgumentParser(description="Draw detected OCR boxes on a receipt image for visual debugging.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", default="outputs/debug")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = ImagePreprocessor()
    tmp_processed = output_dir / f"__tmp_{image_path.stem}.jpg"
    preprocessor.preprocess(str(image_path), str(tmp_processed))

    ocr_engine = PaddleOCREngine()
    ocr_data = ocr_engine.run(str(tmp_processed))

    image = cv2.imread(str(tmp_processed))
    tmp_processed.unlink(missing_ok=True)

    for line in ocr_data["lines"]:
        box = line["box"]
        color = confidence_color(line["confidence"])
        pts = [tuple(pt) for pt in box]
        for i in range(4):
            cv2.line(image, pts[i], pts[(i + 1) % 4], color, 2)
        label = f"{line['confidence']:.2f}"
        cv2.putText(image, label, (pts[0][0], max(pts[0][1] - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    output_path = output_dir / f"{image_path.stem}_boxes.jpg"
    cv2.imwrite(str(output_path), image)

    print(f"[OK] {len(ocr_data['lines'])} boxes drawn.")
    print(f"[OK] Saved: {output_path}")
    print("[NEXT] Open that image. Any area with printed text but NO box around it "
          "is a detector miss (fix: preprocessing/contrast, or detector fine-tuning). "
          "Red/yellow boxes are low-confidence reads (fix: recognition fine-tuning). "
          "If the amount/date really isn't printed anywhere on the receipt, that's "
          "just this document's layout - nothing to fix.")


if __name__ == "__main__":
    main()
