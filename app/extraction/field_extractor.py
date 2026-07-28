import re
from typing import Optional

from app.schemas import ExtractedField, ExtractedFields
from app.utils.text_normalizer import clean_numeric_text, contains_term


BANK_KEYWORDS = {
    "ملت": ["ملت", "بانک ملت"],
    "ملی": ["ملی", "بانک ملی"],
    "صادرات": ["صادرات", "بانک صادرات"],
    "تجارت": ["تجارت", "بانک تجارت"],
    "سپه": ["سپه", "بانک سپه"],
    "پارسیان": ["پارسیان", "بانک پارسیان"],
    "پاسارگاد": ["پاسارگاد", "بانک پاسارگاد"],
    "سامان": ["سامان", "بانک سامان"],
    "آینده": ["آینده", "بانک آینده"],
    "اقتصاد نوین": ["اقتصاد نوین", "بانک اقتصاد نوین"],
    "کشاورزی": ["کشاورزی", "بانک کشاورزی"],
    "رفاه": ["رفاه", "بانک رفاه"],
    "شهر": ["شهر", "بانک شهر"],
    "سینا": ["سینا", "بانک سینا"],
    "مسکن": ["مسکن", "بانک مسکن"],
    "دی": ["دی", "بانک دی"],
    "انصار": ["انصار", "بانک انصار"],
    "مهر ایران": ["مهر ایران", "بانک مهر ایران"],
    "رسالت": ["رسالت", "بانک رسالت"],
}

DATE_PATTERNS = [
    r"(1[34]\d{2}/\d{1,2}/\d{1,2})",
    r"(1[34]\d{2}-\d{1,2}-\d{1,2})",
    r"(\d{1,2}/\d{1,2}/1[34]\d{2})",
    r"(\d{1,2}-\d{1,2}-1[34]\d{2})",
]
RTL_DATE_PATTERNS = [
    r"(\d{1,2})[/.\u066B\u066Cر-]+(1[34]\d{2})[/.\u066B\u066Cر-]+(\d{1,2})",
]

# "ارجاع" / "شماره ارجاع" ("reference [number]") added after seeing a real
# receipt that uses this phrasing instead of "پیگیری" - both mean the same
# thing on Iranian bank receipts (transaction reference/tracking number).
TRACKING_KEYWORDS = [
    "شماره پیگیری",
    "کد پیگیری",
    "شماره رهگیری",
    "کد رهگیری",
    "پیگیری",
    "رهگیری",
    "شماره مرجع",
    "شماره تراکنش",
    "شماره سند",
    "شماره ارجاع",
    "کد ارجاع",
    "ارجاع",
]

AMOUNT_KEYWORDS = [
    "مبلغ",
    "مبلغ تراکنش",
    "مبلغ پرداخت",
    "مبلغ واریز",
    "مبلغ انتقال",
    "مبلغ انتقالی",
    "ریال",
    "تومان",
]

CURRENCY_KEYWORDS = {
    "IRR": ["ریال"],
    "TOMAN": ["تومان"],
}

# How close two detected boxes' vertical centers must be (in pixels) to be
# treated as "the same visual row" - i.e. a label in one box and its value
# in a neighboring box, which is extremely common on Iranian receipts where
# every field is its own small detection box. Tuned against real receipt
# coordinates (~40px line height); if your images are a very different
# resolution/DPI, adjust this (or better: scale it by the image's own
# median box height - see ImagePreprocessor if you standardize image size).
ROW_GROUPING_Y_THRESHOLD = 22


class FieldExtractor:
    VERSION = "rule-based-fields-v2"  # bumped: fixed double-normalization bug, added row grouping

    def extract(self, raw_text: str, normalized_text: str, lines: list[dict]) -> ExtractedFields:
        fields = ExtractedFields()
        rows = self._group_lines_into_rows(lines)

        bank = self._extract_bank_name(normalized_text, lines)
        if bank:
            fields.bank_name = ExtractedField(
                value=bank,
                confidence=0.85,
                source_text=bank,
                method="keyword_match",
            )

        date_val, date_src = self._extract_date(normalized_text, lines)
        if date_val:
            fields.date = ExtractedField(
                value=date_val,
                confidence=0.80,
                source_text=date_src,
                method="regex_date",
            )

        amount_val, amount_src, currency, amount_method = self._extract_amount(lines, rows)
        if amount_val is not None:
            fields.amount = ExtractedField(
                value=amount_val,
                confidence=0.78 if amount_method != "global_fallback" else 0.55,
                source_text=amount_src,
                method=amount_method,
            )
            fields.currency = ExtractedField(
                value=currency,
                confidence=0.75,
                source_text=amount_src,
                method="keyword_currency",
            )

        tracking_val, tracking_src, tracking_method = self._extract_tracking_number(lines, rows)
        if tracking_val:
            fields.tracking_number = ExtractedField(
                value=tracking_val,
                confidence=0.82 if tracking_method != "global_fallback" else 0.55,
                source_text=tracking_src,
                method=tracking_method,
            )

        return fields

    @staticmethod
    def _y_center(box: list[list[int]]) -> float:
        ys = [pt[1] for pt in box]
        return (min(ys) + max(ys)) / 2

    def _group_lines_into_rows(self, lines: list[dict]) -> list[list[dict]]:
        """
        Groups detected line-boxes into visual rows using vertical-center
        proximity, so a label box ("مبلغ") and a value box (the amount,
        in a separate detection right next to it) can be matched together
        even though PaddleOCR gave them separate entries.
        """
        if not lines:
            return []

        sortable = [l for l in lines if l.get("box")]
        sortable.sort(key=lambda l: self._y_center(l["box"]))

        rows: list[dict] = []
        for line in sortable:
            center = self._y_center(line["box"])
            if rows and abs(center - rows[-1]["last_center"]) < ROW_GROUPING_Y_THRESHOLD:
                rows[-1]["lines"].append(line)
                rows[-1]["last_center"] = center
            else:
                rows.append({"last_center": center, "lines": [line]})

        return [r["lines"] for r in rows]

    def _extract_bank_name(self, normalized_text: str, lines: list[dict]) -> Optional[str]:
        # normalized_text and every line's "normalized_text" are ALREADY
        # normalize_text() output (done once in PaddleOCREngine.run) -
        # do NOT call normalize_text() on them again here. Re-normalizing
        # already-fixed RTL text flips it back into reversed/garbled form.
        for bank_name, keywords in BANK_KEYWORDS.items():
            for kw in keywords:
                if contains_term(normalized_text, kw):
                    return bank_name

        for line in lines[:5]:
            t = line["normalized_text"]
            for bank_name, keywords in BANK_KEYWORDS.items():
                for kw in keywords:
                    if contains_term(t, kw):
                        return bank_name
        return None

    def _extract_date(self, normalized_text: str, lines: list[dict]) -> tuple[Optional[str], Optional[str]]:
        all_candidates = [normalized_text] + [line["normalized_text"] for line in lines]
        for txt in all_candidates:
            for pattern in DATE_PATTERNS:
                m = re.search(pattern, txt)
                if m:
                    normalized = self._normalize_jalali_date(m.group(1))
                    if normalized:
                        return normalized, txt
            for pattern in RTL_DATE_PATTERNS:
                match = re.search(pattern, txt)
                if match:
                    day, year, month = match.groups()
                    normalized = self._normalize_jalali_date(f"{year}/{month}/{day}")
                    if normalized:
                        return normalized, txt
        return None, None

    @staticmethod
    def _normalize_jalali_date(value: str) -> Optional[str]:
        parts = re.split(r"[/.-]", value)
        if len(parts) != 3:
            return None
        if len(parts[0]) == 4:
            year, month, day = parts
        else:
            day, month, year = parts
        year_value, month_value, day_value = int(year), int(month), int(day)
        if not 1300 <= year_value <= 1499:
            return None
        if not 1 <= month_value <= 12 or not 1 <= day_value <= 31:
            return None
        return f"{year_value:04d}/{month_value:02d}/{day_value:02d}"

    def _numbers_in_range(
        self,
        text: str,
        low: int = 1000,
        high: int = 1_000_000_000_000_000,
    ) -> list[tuple[int, str]]:
        """Returns (value, matched_substring) pairs for digit runs in a plausible amount range."""
        out = []
        for candidate in re.findall(r"\d(?:[\d,\u066C،.\sر]*\d)?", text):
            cleaned = clean_numeric_text(candidate)
            if cleaned.isdigit():
                value = int(cleaned)
                if low <= value <= high:
                    out.append((value, candidate))
        return out

    def _extract_amount(
        self, lines: list[dict], rows: list[list[dict]]
    ) -> tuple[Optional[int], Optional[str], Optional[str], Optional[str]]:
        def currency_in(txt: str) -> Optional[str]:
            for c, kws in CURRENCY_KEYWORDS.items():
                if any(k in txt for k in kws):
                    return c
            return None

        # 1. Same-line: a line that has both the keyword AND a number in it.
        for line in lines:
            txt = line["normalized_text"]
            if any(kw in txt for kw in AMOUNT_KEYWORDS):
                candidates = self._numbers_in_range(txt)
                if candidates:
                    value, matched = max(candidates, key=lambda c: c[0])
                    return value, line["text"], currency_in(txt) or "IRR", "keyword_same_line"

        # 2. Same/adjacent rows: receipts often put the amount value one
        # printed row above or below the "مبلغ" / currency label.
        for row_index, row in enumerate(rows):
            row_text = " ".join(l["normalized_text"] for l in row)
            if any(kw in row_text for kw in AMOUNT_KEYWORDS):
                best = self._best_amount_candidate(row)
                if best:
                    return best[0], best[1], currency_in(row_text) or "IRR", "keyword_same_row"
                for offset in (-1, 1):
                    neighbor_index = row_index + offset
                    if not 0 <= neighbor_index < len(rows):
                        continue
                    best = self._best_amount_candidate(rows[neighbor_index])
                    if best:
                        neighbor_text = " ".join(
                            line["normalized_text"] for line in rows[neighbor_index]
                        )
                        return (
                            best[0],
                            best[1],
                            currency_in(f"{row_text} {neighbor_text}") or "IRR",
                            "keyword_adjacent_row",
                        )

        # 3. Last resort: biggest plausible number anywhere (fragile - flag it as
        #    low confidence via the "global_fallback" method so evaluate_ocr.py /
        #    the review UI can surface it for a human to double-check).
        best = None
        best_src = None
        for line in lines:
            txt = line["normalized_text"]
            for value, matched in self._numbers_in_range(txt):
                if best is None or value > best:
                    best = value
                    best_src = line["text"]
        if best is not None:
            return best, best_src, "IRR", "global_fallback"

        return None, None, None, None

    def _best_amount_candidate(self, row: list[dict]) -> Optional[tuple[int, str]]:
        candidates = []
        for line in row:
            text = line["normalized_text"]
            if any(keyword in text for keyword in TRACKING_KEYWORDS):
                continue
            digit_count = sum(character.isdigit() for character in text)
            for value, _ in self._numbers_in_range(text):
                candidates.append((value, line["text"], digit_count))
        if not candidates:
            return None
        value, source, _ = max(candidates, key=lambda item: (item[2], item[0]))
        return value, source

    def _extract_tracking_number(
        self, lines: list[dict], rows: list[list[dict]]
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        # 1. Same line
        for line in lines:
            txt = line["normalized_text"]
            if any(kw in txt for kw in TRACKING_KEYWORDS):
                nums = re.findall(r"\d{6,20}", txt)
                if nums:
                    return nums[-1], line["text"], "keyword_same_line"

        # 2. Same row (label and the reference number are frequently split
        #    into separate boxes on Iranian receipts - see the real example
        #    that motivated this: "شماره" | "٧٣٩٨٧١٨١٤٤٥" | ":عاجرإ" as three
        #    separate boxes on one visual row).
        for row in rows:
            row_text = " ".join(l["normalized_text"] for l in row)
            if any(kw in row_text for kw in TRACKING_KEYWORDS):
                for line in row:
                    nums = re.findall(r"\d{6,20}", line["normalized_text"])
                    if nums:
                        return nums[-1], line["text"], "keyword_same_row"

        # 3. Fallback: first long digit run anywhere, in document order.
        for line in lines:
            nums = re.findall(r"\d{8,20}", line["normalized_text"])
            if nums:
                return nums[-1], line["text"], "global_fallback"

        return None, None, None
