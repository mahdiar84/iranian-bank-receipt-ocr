"""
Evaluates the OCR pipeline against a human-corrected label CSV (the
output of scripts/prepare_labels.py after you've fixed the
`corrected_text` / field columns).

Reports:
  - CER (Character Error Rate) and WER (Word Error Rate) on full-receipt
    text, comparing predicted vs. corrected_text
  - Field-level accuracy for bank_name, amount, currency, date,
    tracking_number (exact match after normalization)
  - Per-image breakdown so you can find the worst offenders and look
    for a pattern (a specific bank, blurry photos, a certain field)

Also registers the run in app/model_registry.py so you can track
whether a fine-tuned checkpoint actually improved things.

Usage:
    python scripts/evaluate_ocr.py --labels labels/test_labels.csv --report outputs/eval_report.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline
from app.model_registry import ModelRegistry
from app.utils.text_normalizer import canonicalize_text

FIELD_NAMES = ["bank_name", "amount", "currency", "date", "tracking_number"]


def edit_distance(a: list, b: list) -> int:
    """Standard Levenshtein distance over a sequence of tokens (chars or words)."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def cer(predicted: str, ground_truth: str) -> float:
    gt = list(ground_truth)
    if not gt:
        return 0.0 if not predicted else 1.0
    return edit_distance(list(predicted), gt) / len(gt)


def wer(predicted: str, ground_truth: str) -> float:
    gt = ground_truth.split()
    if not gt:
        return 0.0 if not predicted.strip() else 1.0
    return edit_distance(predicted.split(), gt) / len(gt)


def fields_match(predicted_value, ground_truth_str: str) -> bool:
    gt = (ground_truth_str or "").strip()
    if not gt:
        return predicted_value in (None, "")
    if predicted_value is None:
        return False
    return canonicalize_text(str(predicted_value)) == canonicalize_text(gt)


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCR pipeline against corrected labels.")
    parser.add_argument("--labels", required=True, help="Corrected labels CSV (from prepare_labels.py)")
    parser.add_argument("--report", default="outputs/eval_report.json")
    parser.add_argument("--model-version-note", default="", help="Freeform note, e.g. 'baseline' or 'finetune-v1'")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with open(labels_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    pipeline = OCRPipeline()
    per_image = []
    cer_scores, wer_scores = [], []
    field_correct = {name: 0 for name in FIELD_NAMES}
    field_total = {name: 0 for name in FIELD_NAMES}

    for row in rows:
        image_path = row["image_path"]
        gt_text = canonicalize_text((row.get("corrected_text") or "").replace(" | ", "\n"))

        try:
            result = pipeline.process_receipt(image_path)
        except Exception as e:
            per_image.append({"image_path": image_path, "error": str(e)})
            continue

        pred_text = canonicalize_text(result["normalized_text"])
        c = cer(pred_text, gt_text)
        w = wer(pred_text, gt_text)
        cer_scores.append(c)
        wer_scores.append(w)

        field_results = {}
        for name in FIELD_NAMES:
            gt_value = row.get(name, "")
            predicted_value = result["fields"][name]["value"]
            is_correct = fields_match(predicted_value, gt_value)
            field_results[name] = {
                "predicted": predicted_value,
                "ground_truth": gt_value,
                "correct": is_correct,
            }
            field_total[name] += 1
            if is_correct:
                field_correct[name] += 1

        per_image.append({
            "image_path": image_path,
            "cer": round(c, 4),
            "wer": round(w, 4),
            "average_confidence": result["average_confidence"],
            "fields": field_results,
        })

    field_accuracy = {
        name: (field_correct[name] / field_total[name] if field_total[name] else None)
        for name in FIELD_NAMES
    }
    overall_field_accuracy = (
        sum(field_correct.values()) / sum(field_total.values()) if sum(field_total.values()) else None
    )

    summary = {
        "num_images": len(rows),
        "num_evaluated": len(cer_scores),
        "mean_cer": round(sum(cer_scores) / len(cer_scores), 4) if cer_scores else None,
        "mean_wer": round(sum(wer_scores) / len(wer_scores), 4) if wer_scores else None,
        "field_accuracy": {k: (round(v, 4) if v is not None else None) for k, v in field_accuracy.items()},
        "field_accuracy_overall": round(overall_field_accuracy, 4) if overall_field_accuracy is not None else None,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_image": per_image}, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[OK] Full report: {report_path}")

    # Log to the model registry so runs are comparable over time
    registry = ModelRegistry()
    entry = registry.register(
        model_version="paddleocr-baseline-v1",   # bump this string once you export a fine-tuned model
        preprocess_version="opencv-baseline-v1",
        metrics=summary,
        notes=args.model_version_note,
    )
    print(f"[OK] Registered evaluation run at {entry['registered_at']}")


if __name__ == "__main__":
    main()
