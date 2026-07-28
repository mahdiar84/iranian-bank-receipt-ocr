from app.quality.assessor import QualityAssessor
from app.schemas import ExtractedField, ExtractedFields


def test_complete_high_confidence_receipt_skips_review():
    fields = ExtractedFields(
        bank_name=ExtractedField(value="سامان", confidence=0.9),
        amount=ExtractedField(value=100000, confidence=0.9, method="keyword_same_row"),
        date=ExtractedField(value="1403/01/01", confidence=0.8),
        tracking_number=ExtractedField(
            value="123456789", confidence=0.9, method="keyword_same_row"
        ),
    )

    result = QualityAssessor().assess(average_confidence=0.9, line_count=12, fields=fields)

    assert result.needs_review is False
    assert result.required_fields_present == 4
