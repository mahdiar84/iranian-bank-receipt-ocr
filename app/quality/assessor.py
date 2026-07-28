from app.config import OCR_REVIEW_THRESHOLD
from app.schemas import ExtractedFields, QualityAssessment


class QualityAssessor:
    VERSION = "receipt-quality-v1"
    REQUIRED_FIELDS = ("bank_name", "amount", "date", "tracking_number")

    def assess(
        self,
        average_confidence: float,
        line_count: int,
        fields: ExtractedFields,
    ) -> QualityAssessment:
        reasons: list[str] = []
        present = 0
        field_confidences = []

        for name in self.REQUIRED_FIELDS:
            field = getattr(fields, name)
            if field.value not in (None, ""):
                present += 1
                field_confidences.append(field.confidence)
            else:
                reasons.append(f"missing_{name}")

        coverage = present / len(self.REQUIRED_FIELDS)
        extraction_confidence = (
            sum(field_confidences) / len(field_confidences) if field_confidences else 0.0
        )
        score = 0.5 * average_confidence + 0.3 * coverage + 0.2 * extraction_confidence

        if average_confidence < 0.65:
            reasons.append("low_ocr_confidence")
        if line_count < 3:
            reasons.append("too_few_text_lines")
        if fields.amount.method == "global_fallback":
            reasons.append("amount_from_fallback")
            score -= 0.08
        if fields.tracking_number.method == "global_fallback":
            reasons.append("tracking_number_from_fallback")
            score -= 0.08

        score = max(0.0, min(score, 1.0))
        return QualityAssessment(
            score=round(score, 4),
            needs_review=score < OCR_REVIEW_THRESHOLD or bool(reasons),
            reasons=sorted(set(reasons)),
            required_fields_present=present,
            required_fields_total=len(self.REQUIRED_FIELDS),
        )
