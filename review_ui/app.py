"""
Review UI - a standalone Streamlit app (no backend/API needed) for:

  1. Browsing a folder of receipt images, seeing the OCR pipeline's
     current prediction, and correcting fields when it's wrong.
  2. Reviewing duplicate-engine decisions ("needs_review" cases go here
     for a human to confirm duplicate / not duplicate).
  3. Saving corrections to a CSV so they feed back into
     scripts/evaluate_ocr.py and fine-tuning label files.

Run it with:
    streamlit run review_ui/app.py

This deliberately doesn't touch a database - corrections are appended
to a local CSV (outputs/review_corrections.csv) and duplicate decisions
update outputs/duplicate_ledger.json via the same DuplicateEngine class
scripts use. Wire it to Person 1's API later by replacing the two
`save_correction` / `confirm_duplicate_decision` functions with API
calls - the UI logic above them doesn't need to change.
"""

import csv
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline
from app.classification.template_classifier import TemplateClassifier
from app.duplicate.duplicate_engine import DuplicateEngine
from app.duplicate.hashing import sha256_file, dhash
from app.duplicate.scoring import score_pair

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CORRECTIONS_CSV = Path("outputs/review_corrections.csv")
FIELD_NAMES = ["bank_name", "amount", "currency", "date", "tracking_number"]


def find_label_json(image_path: Path) -> Path:
    """Same matching convention as scripts/populate_labels_json.py."""
    candidate_a = image_path.with_suffix(".json")
    if candidate_a.exists():
        return candidate_a
    candidate_b = image_path.parent / f"{image_path.name}.json"
    if candidate_b.exists():
        return candidate_b
    return candidate_a


@st.cache_resource
def get_pipeline():
    return OCRPipeline()


@st.cache_resource
def get_classifier():
    return TemplateClassifier()


@st.cache_resource
def get_duplicate_engine():
    return DuplicateEngine(ledger_path="outputs/duplicate_ledger.json")


@st.cache_data(show_spinner="Running OCR pipeline...")
def run_ocr(image_path: str):
    return get_pipeline().process_receipt(image_path)


def save_correction(image_path: str, corrected_fields: dict, corrected_text: str):
    CORRECTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CORRECTIONS_CSV.exists()
    with open(CORRECTIONS_CSV, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "corrected_text", *FIELD_NAMES])
        if not file_exists:
            writer.writeheader()
        writer.writerow({"image_path": image_path, "corrected_text": corrected_text, **corrected_fields})


def save_to_label_json(image_path: Path, ocr_result: dict, corrected_fields: dict, corrected_text: str):
    """Writes into the same per-image JSON file scripts/populate_labels_json.py
    and scripts/collect_labels_from_json.py use, so this UI and the CLI
    scripts stay in sync on one dataset labeling format."""
    label_path = find_label_json(image_path)
    record = {
        "image": image_path.name,
        "status": "labeled",
        "ocr_prediction": {
            "model_version": ocr_result["model_version"],
            "average_confidence": ocr_result["average_confidence"],
            "normalized_text": ocr_result["normalized_text"],
            "template_match": ocr_result.get("template_match", {}),
            "fields": {name: ocr_result["fields"][name]["value"] for name in FIELD_NAMES},
        },
        "ground_truth": {
            "text": corrected_text,
            **corrected_fields,
        },
        "needs_review": False,
    }
    label_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return label_path


def confirm_duplicate_decision(image_path: str, ocr_result: dict, is_duplicate: bool, receipt_id: str):
    engine = get_duplicate_engine()
    if not is_duplicate:
        engine.register(image_path, ocr_result, receipt_id=receipt_id)


def collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


st.set_page_config(page_title="Receipt OCR Review", layout="wide")
st.title("Receipt OCR - Review & QA")

with st.sidebar:
    st.header("Dataset")
    folder_input = st.text_input("Image folder", value="outputs/processed")
    images = collect_images(Path(folder_input))
    st.caption(f"{len(images)} image(s) found")
    if not images:
        st.stop()

    selected = st.selectbox("Image", options=images, format_func=lambda p: p.name)

tab_review, tab_duplicates, tab_batch = st.tabs(["Field review", "Duplicate check", "Batch / edge cases"])

with tab_review:
    col_img, col_data = st.columns([1, 1])

    with col_img:
        st.image(str(selected), caption=selected.name, use_container_width=True)

    result = run_ocr(str(selected))
    classification = get_classifier().classify(result["lines"])

    with col_data:
        st.subheader("Template match")
        st.write(f"**Bank (classifier):** {classification.bank}  "
                 f"(confidence {classification.confidence:.2f})")

        st.subheader("Extracted fields (edit if wrong)")
        corrected = {}
        for name in FIELD_NAMES:
            field_data = result["fields"][name]
            current = field_data["value"]
            conf = field_data["confidence"]
            label = f"{name}  (model confidence: {conf:.2f})"
            corrected[name] = st.text_input(label, value="" if current is None else str(current), key=f"field_{name}")

        st.subheader("Full OCR text")
        corrected_text = st.text_area(
            "corrected_text",
            value=result["normalized_text"],
            height=200,
        )

        st.metric("Average OCR confidence", f"{result['average_confidence']:.2f}")

        if st.button("Save correction", type="primary"):
            label_path = save_to_label_json(selected, result, corrected, corrected_text)
            st.success(f"Saved to {label_path}")

    with st.expander("Raw OCR lines (debug)"):
        for line in result["lines"]:
            st.write(f"`{line['confidence']:.2f}` {line['text']}")

with tab_duplicates:
    st.subheader("Duplicate check against the ledger")
    engine = get_duplicate_engine()
    receipt_id = st.text_input("Receipt ID for this image", value=selected.stem)

    if st.button("Run duplicate check"):
        check = engine.check(str(selected), result, receipt_id=receipt_id)
        st.write(f"**Decision:** `{check.decision}`")

        if check.best_match:
            st.write(f"Best match: `{check.best_match.receipt_id}` "
                     f"(score {check.best_match.score:.1f})")
            st.json(check.best_match.components)
            st.write("Reasons:")
            for reason in check.best_match.reasons:
                st.write(f"- {reason}")
        else:
            st.info("No matches found in the ledger.")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Confirm: NOT a duplicate -> register it"):
                confirm_duplicate_decision(str(selected), result, is_duplicate=False, receipt_id=receipt_id)
                st.success("Registered in the ledger.")
        with col_b:
            if st.button("Confirm: IS a duplicate -> skip"):
                st.warning("Marked as duplicate. Not added to the ledger.")

with tab_batch:
    st.subheader("Edge cases across the current folder")
    st.caption("Flags low-confidence OCR and ambiguous duplicate matches so you can triage quickly.")

    if st.button("Scan folder"):
        rows = []
        engine = get_duplicate_engine()
        for img in images:
            r = run_ocr(str(img))
            check = engine.check(str(img), r, receipt_id=img.stem)
            rows.append({
                "image": img.name,
                "avg_confidence": round(r["average_confidence"], 3),
                "bank": r["fields"]["bank_name"]["value"],
                "amount": r["fields"]["amount"]["value"],
                "duplicate_decision": check.decision,
            })
        st.dataframe(rows, use_container_width=True)

        low_conf = [r for r in rows if r["avg_confidence"] < 0.7]
        needs_review = [r for r in rows if r["duplicate_decision"] == "needs_review"]
        st.write(f"**{len(low_conf)}** low-confidence images, **{len(needs_review)}** ambiguous duplicates.")
