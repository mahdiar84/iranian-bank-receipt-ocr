import json

from scripts.repair_split_leakage import repair


def add_receipt(root, split, name, content):
    split_dir = root / split
    split_dir.mkdir(exist_ok=True)
    image = split_dir / f"{name}.jpg"
    image.write_bytes(content)
    image.with_suffix(".json").write_text(json.dumps({"image": name}), encoding="utf-8")
    return image


def test_repair_preserves_test_copy_and_quarantines_train_copy(tmp_path):
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    train_image = add_receipt(tmp_path, "train", "train_copy", b"duplicate")
    test_image = add_receipt(tmp_path, "test", "test_copy", b"duplicate")
    add_receipt(tmp_path, "val", "unique", b"unique")

    quarantine = tmp_path / "quarantine"
    report = repair(tmp_path, quarantine)

    assert test_image.exists()
    assert not train_image.exists()
    assert (quarantine / "train" / train_image.name).exists()
    assert report["quarantined_images"] == 1
