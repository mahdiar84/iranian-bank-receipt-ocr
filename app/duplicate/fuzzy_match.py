"""
Fuzzy matching on OCR text.

Two receipts can be duplicates even when the raw pixels differ a lot
(different photo angle, different lighting, re-scan) - what matters is
whether the *text content* matches. This wraps rapidfuzz with a couple
of receipt-specific conveniences: normalization before comparing, and
a token-based ratio that's tolerant of OCR line-order noise.
"""

from rapidfuzz import fuzz

from app.utils.text_normalizer import normalize_text


def text_similarity(text_a: str, text_b: str) -> float:
    """
    Returns 0..100 similarity between two OCR text blobs, tolerant of
    word reordering (common when OCR line order differs slightly
    between two scans of the same receipt).
    """
    a = normalize_text(text_a or "")
    b = normalize_text(text_b or "")
    if not a or not b:
        return 0.0
    return fuzz.token_sort_ratio(a, b)


def field_similarity(value_a, value_b) -> float:
    """
    Similarity for a single extracted field value (amount, tracking
    number, date, bank name). Falls back to exact-match semantics for
    numeric fields, fuzzy string match otherwise.
    """
    if value_a is None or value_b is None:
        return 0.0

    if isinstance(value_a, (int, float)) and isinstance(value_b, (int, float)):
        return 100.0 if value_a == value_b else 0.0

    return fuzz.ratio(normalize_text(str(value_a)), normalize_text(str(value_b)))
