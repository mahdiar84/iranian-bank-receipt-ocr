from app.utils.text_normalizer import (
    canonicalize_text,
    clean_numeric_text,
    contains_term,
    normalize_text,
)


def test_normalize_text_fixes_paddle_rtl_and_digits():
    assert normalize_text("ناماس ١٢٣") == "123 سامان"


def test_canonicalize_text_does_not_reverse_logical_persian():
    assert canonicalize_text("بانک سامان") == "بانک سامان"


def test_clean_numeric_text_handles_persian_separators():
    assert clean_numeric_text("۱۲٬۳۴۵٬۶۷۸") == "12345678"


def test_short_bank_keyword_requires_a_token_boundary():
    assert contains_term("بانک دی", "دی") is True
    assert contains_term("رسید پرداخت", "دی") is False


def test_spaced_persian_keyword_is_matched():
    assert contains_term("باانک کشا ورزى", "کشاورزی") is True


def test_rtl_thousands_groups_are_reassembled():
    assert clean_numeric_text("٠٠٠ر٠٠٠ر١٠") == "10000000"
