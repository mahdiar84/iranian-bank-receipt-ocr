import re


PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ENGLISH_DIGITS = "0123456789"

DIGIT_MAP = {}
for p, e in zip(PERSIAN_DIGITS, ENGLISH_DIGITS):
    DIGIT_MAP[p] = e
for a, e in zip(ARABIC_DIGITS, ENGLISH_DIGITS):
    DIGIT_MAP[a] = e

CHAR_MAP = {
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ة": "ه",
    "ۀ": "ه",
    "ؤ": "و",
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
}

SEPARATORS_PATTERN = re.compile(r"[,،.\u066B\u066C\u200C\u00A0\sر]")
ARABIC_SCRIPT_PATTERN = re.compile(r"[\u0600-\u06FF]")
PRESERVE_RUN_PATTERN = re.compile(r"[0-9A-Za-z]+")
DIACRITICS_PATTERN = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")


def normalize_digits(text: str) -> str:
    return "".join(DIGIT_MAP.get(ch, ch) for ch in text)


def normalize_chars(text: str) -> str:
    return "".join(CHAR_MAP.get(ch, ch) for ch in text)


def normalize_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fix_rtl_order(text: str) -> str:
    """
    PaddleOCR's Arabic-script recognizer reads characters in left-to-right
    visual/scan order instead of logical RTL reading order, so Persian
    words come out character-mirrored (e.g. "سامان" is read back as
    "ناماس", "شماره" as "هرامش"). Numbers are read correctly already
    (Unicode keeps digit runs left-to-right even inside RTL text), so:
    reverse the whole string, then reverse each digit/Latin run back to
    its original order.

    MUST run after normalize_digits (Eastern Arabic-Indic digits like
    ٠-٩ sit inside the same Unicode block as Arabic letters, so a
    pure-number line would incorrectly get flagged as "has Arabic
    script" and reversed if this runs before digit conversion to ASCII).

    Lines with no Arabic-script letters (already-ASCII numbers, "X X X"
    placeholders, Latin text) are returned unchanged.
    """
    if not ARABIC_SCRIPT_PATTERN.search(text):
        return text
    reversed_text = text[::-1]
    return PRESERVE_RUN_PATTERN.sub(lambda m: m.group(0)[::-1], reversed_text)


def normalize_text(text: str) -> str:
    text = normalize_digits(text)
    text = normalize_chars(text)
    text = text.replace("ـ", "")
    text = fix_rtl_order(text)
    text = normalize_spaces(text)
    return text


def canonicalize_text(text: str) -> str:
    """Normalize already-logical text without applying RTL reversal again."""
    text = normalize_digits(text or "")
    text = normalize_chars(text)
    text = DIACRITICS_PATTERN.sub("", text)
    text = text.replace("ـ", "").replace("\u200c", " ")
    return normalize_spaces(text).casefold()


def contains_term(text: str, term: str) -> bool:
    canonical_text = canonicalize_text(text)
    canonical_term = canonicalize_text(term)
    if not canonical_term:
        return False
    if len(canonical_term) <= 3:
        return re.search(
            rf"(?<!\w){re.escape(canonical_term)}(?!\w)",
            canonical_text,
        ) is not None
    if canonical_term in canonical_text:
        return True
    compact_text = re.sub(r"\W+", "", canonical_text)
    compact_term = re.sub(r"\W+", "", canonical_term)
    return len(compact_term) >= 4 and compact_term in compact_text


def clean_numeric_text(text: str) -> str:
    text = canonicalize_text(text)
    groups = re.split(r"[,،.\u066B\u066C\sر]+", text)
    groups = [group for group in groups if group]
    if (
        len(groups) >= 2
        and len(groups[0]) == 3
        and len(groups[-1]) <= 3
        and all(group.isdigit() for group in groups)
    ):
        text = "".join(reversed(groups))
    text = SEPARATORS_PATTERN.sub("", text)
    return text


def extract_numbers(text: str) -> list[str]:
    text = normalize_text(text)
    return re.findall(r"\d+", text)
