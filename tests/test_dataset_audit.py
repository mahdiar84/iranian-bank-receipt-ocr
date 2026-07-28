import json

from scripts.audit_dataset import audit_dataset


def write_receipt(split_dir, name, content):
    image_path = split_dir / f"{name}.jpg"
    image_path.write_bytes(content)
    label_path = split_dir / f"{name}.json"
    label_path.write_text(
        json.dumps(
            {
                "status": "labeled",
                "ground_truth": {"text": "ok"},
            }
        ),
        encoding="utf-8",
    )


def test_audit_detects_exact_cross_split_leak(tmp_path):
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()

    write_receipt(tmp_path / "train", "a", b"same")
    write_receipt(tmp_path / "val", "b", b"different")
    write_receipt(tmp_path / "test", "c", b"same")

    report = audit_dataset(tmp_path)

    assert len(report["exact_cross_split_duplicate_groups"]) == 1
    assert report["ready_for_evaluation"] is False
