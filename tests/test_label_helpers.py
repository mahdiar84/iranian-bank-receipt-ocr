import json

from scripts.collect_labels_from_json import find_image_for_json
from scripts.populate_labels_json import is_untouched


def test_legacy_empty_label_is_treated_as_unlabeled(tmp_path):
    label_path = tmp_path / "receipt.json"
    label_path.write_text(
        json.dumps(
            {
                "extracted_fields": {
                    "bank_name": None,
                    "amount": None,
                    "date": None,
                    "reference_number": None,
                },
                "raw_text": None,
            }
        ),
        encoding="utf-8",
    )

    assert is_untouched(label_path) is True


def test_jpg_json_convention_resolves_image(tmp_path):
    image_path = tmp_path / "receipt.jpg"
    image_path.write_bytes(b"image")
    label_path = tmp_path / "receipt.jpg.json"
    label_path.write_text("{}", encoding="utf-8")

    assert find_image_for_json(label_path) == image_path
