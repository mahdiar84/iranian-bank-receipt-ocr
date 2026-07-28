from app.extraction.field_extractor import FieldExtractor


def make_line(text, y, confidence=0.9):
    return {
        "text": text,
        "normalized_text": text,
        "confidence": confidence,
        "box": [[0, y], [100, y], [100, y + 20], [0, y + 20]],
    }


def test_extracts_core_fields_from_neighboring_boxes():
    lines = [
        make_line("بانک سامان", 0),
        make_line("تاریخ 1403/04/12", 40),
        make_line("مبلغ", 80),
        make_line("1250000", 82),
        make_line("ریال", 84),
        make_line("شماره پیگیری", 120),
        make_line("73987181445", 122),
    ]
    normalized_text = "\n".join(line["normalized_text"] for line in lines)

    fields = FieldExtractor().extract("", normalized_text, lines)

    assert fields.bank_name.value == "سامان"
    assert fields.date.value == "1403/04/12"
    assert fields.amount.value == 1250000
    assert fields.currency.value == "IRR"
    assert fields.tracking_number.value == "73987181445"


def test_extracts_amount_from_adjacent_printed_row():
    lines = [
        make_line("184217815", 80),
        make_line("مبلغ انتقالی", 110),
        make_line("ریال", 112),
        make_line("شماره پیگیری", 150),
        make_line("73987181445", 152),
    ]
    normalized_text = "\n".join(line["normalized_text"] for line in lines)

    fields = FieldExtractor().extract("", normalized_text, lines)

    assert fields.amount.value == 184217815
    assert fields.amount.method == "keyword_adjacent_row"


def test_extracts_rtl_reordered_jalali_date():
    lines = [make_line("566034 55 21 10ر1405٫04", 20)]

    fields = FieldExtractor().extract("", lines[0]["normalized_text"], lines)

    assert fields.date.value == "1405/04/10"
