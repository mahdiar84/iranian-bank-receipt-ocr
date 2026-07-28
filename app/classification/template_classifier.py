"""
Bank / template classifier.

Runs BEFORE field extraction. Given OCR lines, it decides which Iranian
bank issued the receipt (or "unknown") with a confidence score, and
exposes a per-bank "template" record that the field extractor / duplicate
engine can use to apply bank-specific rules (e.g. some banks put the
tracking number at the top, others at the bottom).

This is intentionally rule-based (fast, explainable, no training data
required). If you outgrow it, swap `TemplateClassifier.classify` for a
small image classifier (e.g. a fine-tuned ResNet on receipt crops) and
keep the same return shape so nothing downstream has to change.
"""

from dataclasses import dataclass, field
from typing import Optional

from app.utils.text_normalizer import canonicalize_text, contains_term, normalize_text

# Keyword variants per bank. Order matters only as a tie-breaker.
# Extend this as you see new receipt formats in your dataset.
BANK_TEMPLATES: dict[str, dict] = {
    "ملت": {
        "keywords": ["ملت", "بانک ملت", "mellat"],
        "tracking_zone": "bottom",   # where tracking numbers usually appear
        "amount_zone": "middle",
    },
    "ملی": {
        "keywords": ["ملی", "بانک ملی", "bank melli"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "صادرات": {
        "keywords": ["صادرات", "بانک صادرات", "saderat"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "تجارت": {
        "keywords": ["تجارت", "بانک تجارت", "tejarat"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "سپه": {
        "keywords": ["سپه", "بانک سپه", "sepah"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "پارسیان": {
        "keywords": ["پارسیان", "بانک پارسیان", "parsian"],
        "tracking_zone": "top",
        "amount_zone": "middle",
    },
    "پاسارگاد": {
        "keywords": ["پاسارگاد", "بانک پاسارگاد", "pasargad"],
        "tracking_zone": "top",
        "amount_zone": "middle",
    },
    "سامان": {
        "keywords": ["سامان", "بانک سامان", "saman"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "آینده": {
        "keywords": ["آینده", "بانک آینده", "ayandeh"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "اقتصاد نوین": {
        "keywords": ["اقتصاد نوین", "بانک اقتصاد نوین", "en bank"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "کشاورزی": {
        "keywords": ["کشاورزی", "بانک کشاورزی", "keshavarzi"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "رفاه": {
        "keywords": ["رفاه", "بانک رفاه", "refah"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "شهر": {
        "keywords": ["بانک شهر", "shahr bank"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "سینا": {
        "keywords": ["سینا", "بانک سینا", "sina"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "مسکن": {
        "keywords": ["مسکن", "بانک مسکن", "maskan"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "دی": {
        "keywords": ["بانک دی", "day bank"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "انصار": {
        "keywords": ["انصار", "بانک انصار", "ansar"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "مهر ایران": {
        "keywords": ["مهر ایران", "بانک مهر ایران"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
    "رسالت": {
        "keywords": ["رسالت", "بانک رسالت", "resalat"],
        "tracking_zone": "bottom",
        "amount_zone": "middle",
    },
}

UNKNOWN_TEMPLATE = "unknown"


@dataclass
class ClassificationResult:
    bank: str = UNKNOWN_TEMPLATE
    confidence: float = 0.0
    matched_keyword: Optional[str] = None
    matched_line_index: Optional[int] = None
    template: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "bank": self.bank,
            "confidence": round(self.confidence, 4),
            "matched_keyword": self.matched_keyword,
            "matched_line_index": self.matched_line_index,
            "template": self.template,
        }


class TemplateClassifier:
    """
    Classifies a receipt into a known bank template.

    Scoring: a keyword match near the top of the receipt (where bank
    logos/headers usually are) scores higher than the same keyword
    found further down. Multiple distinct keyword hits raise confidence.
    """

    VERSION = "template-classifier-rule-v1"

    def __init__(self, templates: dict[str, dict] = None):
        self.templates = templates or BANK_TEMPLATES

    def classify(self, lines: list[dict]) -> ClassificationResult:
        if not lines:
            return ClassificationResult()

        total_lines = len(lines)
        scores: dict[str, float] = {}
        matches: dict[str, tuple[str, int]] = {}

        for idx, line in enumerate(lines):
            text = canonicalize_text(line.get("normalized_text") or normalize_text(line.get("text", "")))
            if not text:
                continue

            position_weight = 1.0 - (idx / max(total_lines, 1)) * 0.45
            line_confidence = float(line.get("confidence", 0.5))

            for bank_name, cfg in self.templates.items():
                for kw in cfg["keywords"]:
                    if contains_term(text, kw):
                        hit_score = 0.45 * position_weight + 0.25 * line_confidence
                        scores[bank_name] = scores.get(bank_name, 0.0) + hit_score
                        matches.setdefault(bank_name, (kw, idx))

        if not scores:
            return ClassificationResult()

        bank = max(scores, key=scores.get)
        confidence = min(0.55 + scores[bank] * 0.35, 0.99)
        keyword, line_index = matches[bank]
        return ClassificationResult(
            bank=bank,
            confidence=confidence,
            matched_keyword=keyword,
            matched_line_index=line_index,
            template=self.templates[bank],
        )
