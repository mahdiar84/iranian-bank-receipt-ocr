"""
Scoring rules: combine several weak signals into one duplicate decision.

Signals, weakest to strongest:
  - perceptual image similarity (dHash)   -> catches re-scans/re-photos
  - OCR text similarity (fuzzy)           -> catches text-level matches
  - tracking_number exact match           -> near-certain duplicate signal
    (a bank tracking/reference number is effectively unique per transaction)
  - amount + date both matching           -> strong secondary signal

Everything is a plain weighted sum in [0, 100] so it's easy to tune
against your own labeled duplicate pairs later (see scripts/evaluate_ocr.py
for the pattern - do the same for duplicate-pair evaluation once you have
labeled pairs).
"""

from dataclasses import dataclass
from enum import Enum

from app.duplicate.fuzzy_match import text_similarity, field_similarity
from app.duplicate.hashing import perceptual_similarity


class DuplicateDecision(str, Enum):
    EXACT_DUPLICATE = "exact_duplicate"     # identical file bytes
    DUPLICATE = "duplicate"                 # high-confidence duplicate
    NEEDS_REVIEW = "needs_review"           # ambiguous, send to a human
    NOT_DUPLICATE = "not_duplicate"


@dataclass
class ScoringWeights:
    image_similarity: float = 0.25
    text_similarity: float = 0.25
    tracking_number_match: float = 0.35
    amount_date_match: float = 0.15

    def total(self) -> float:
        return (
            self.image_similarity
            + self.text_similarity
            + self.tracking_number_match
            + self.amount_date_match
        )


@dataclass
class ScoringThresholds:
    duplicate: float = 88.0      # score >= this -> DUPLICATE
    needs_review: float = 60.0   # score >= this (and < duplicate) -> NEEDS_REVIEW
    # below needs_review -> NOT_DUPLICATE


@dataclass
class ScoreBreakdown:
    total_score: float
    decision: DuplicateDecision
    image_score: float
    text_score: float
    tracking_score: float
    amount_date_score: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "total_score": round(self.total_score, 2),
            "decision": self.decision.value,
            "components": {
                "image_similarity": round(self.image_score, 2),
                "text_similarity": round(self.text_score, 2),
                "tracking_number_match": round(self.tracking_score, 2),
                "amount_date_match": round(self.amount_date_score, 2),
            },
            "reasons": self.reasons,
        }


def score_pair(
    candidate_record: dict,
    existing_record: dict,
    weights: ScoringWeights = None,
    thresholds: ScoringThresholds = None,
) -> ScoreBreakdown:
    """
    candidate_record / existing_record shape (see duplicate_engine.py for
    where this is built):
        {
            "sha256": str,
            "phash": str,
            "normalized_text": str,
            "fields": {
                "amount": {"value": int|None},
                "date": {"value": str|None},
                "tracking_number": {"value": str|None},
                "bank_name": {"value": str|None},
            },
        }
    """
    weights = weights or ScoringWeights()
    thresholds = thresholds or ScoringThresholds()
    reasons: list[str] = []

    # 1. Exact byte-for-byte duplicate short-circuits everything.
    if candidate_record.get("sha256") and candidate_record["sha256"] == existing_record.get("sha256"):
        return ScoreBreakdown(
            total_score=100.0,
            decision=DuplicateDecision.EXACT_DUPLICATE,
            image_score=100.0,
            text_score=100.0,
            tracking_score=100.0,
            amount_date_score=100.0,
            reasons=["Identical file hash (SHA-256) - same file uploaded again."],
        )

    # 2. Perceptual image similarity (0..1 -> 0..100)
    image_score = 0.0
    if candidate_record.get("phash") and existing_record.get("phash"):
        image_score = perceptual_similarity(candidate_record["phash"], existing_record["phash"]) * 100
        if image_score > 90:
            reasons.append(f"Near-identical image content ({image_score:.1f}% similar).")

    # 3. OCR text similarity
    text_score = text_similarity(
        candidate_record.get("normalized_text", ""),
        existing_record.get("normalized_text", ""),
    )
    if text_score > 85:
        reasons.append(f"OCR text is highly similar ({text_score:.1f}%).")

    # 4. Tracking number exact/fuzzy match (strongest single field)
    cand_tracking = _field_value(candidate_record, "tracking_number")
    exist_tracking = _field_value(existing_record, "tracking_number")
    tracking_score = 0.0
    if cand_tracking and exist_tracking:
        tracking_score = field_similarity(cand_tracking, exist_tracking)
        if tracking_score >= 95:
            reasons.append(f"Tracking numbers match ({cand_tracking}).")

    # 5. Amount + date combined
    cand_amount = _field_value(candidate_record, "amount")
    exist_amount = _field_value(existing_record, "amount")
    cand_date = _field_value(candidate_record, "date")
    exist_date = _field_value(existing_record, "date")

    amount_match = cand_amount is not None and cand_amount == exist_amount
    date_match = cand_date is not None and cand_date == exist_date
    amount_date_score = 0.0
    if amount_match and date_match:
        amount_date_score = 100.0
        reasons.append(f"Same amount ({cand_amount}) and same date ({cand_date}).")
    elif amount_match or date_match:
        amount_date_score = 50.0

    total = (
        image_score * weights.image_similarity
        + text_score * weights.text_similarity
        + tracking_score * weights.tracking_number_match
        + amount_date_score * weights.amount_date_match
    ) / weights.total()

    if total >= thresholds.duplicate:
        decision = DuplicateDecision.DUPLICATE
    elif total >= thresholds.needs_review:
        decision = DuplicateDecision.NEEDS_REVIEW
    else:
        decision = DuplicateDecision.NOT_DUPLICATE

    if not reasons:
        reasons.append("No strong matching signal found.")

    return ScoreBreakdown(
        total_score=total,
        decision=decision,
        image_score=image_score,
        text_score=text_score,
        tracking_score=tracking_score,
        amount_date_score=amount_date_score,
        reasons=reasons,
    )


def _field_value(record: dict, field_name: str):
    fields = record.get("fields") or {}
    field_data = fields.get(field_name) or {}
    return field_data.get("value")
