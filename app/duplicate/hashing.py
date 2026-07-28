"""
Hashing utilities for duplicate detection.

Two layers, cheapest first:

1. SHA-256 of raw file bytes -> catches *exact* re-uploads (same file,
   possibly renamed). O(1) dict lookup.

2. Perceptual hash (difference hash / dHash) of the image content ->
   catches near-duplicates: re-scans, re-compressions, screenshots,
   slight crops/rotations of the same physical receipt. Compared with
   Hamming distance; small distance = visually similar image.

dHash is implemented from scratch with PIL + numpy only (no extra
dependency like `imagehash`), so it works with just what's already in
requirements.txt.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path: str | Path) -> str:
    """Exact-match hash of the raw file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: str | Path, hash_size: int = 16) -> str:
    """
    Difference hash: robust to compression/resizing, sensitive to real
    content changes. Returns a hex string of length hash_size^2/4-ish.

    hash_size=16 (default) gives a 256-bit hash - a good balance of
    sensitivity vs. false positives for receipt-sized images. Bump it
    down to 8 for a coarser/faster hash if you have huge volumes.
    """
    image = Image.open(path).convert("L")  # grayscale
    # resize to (hash_size+1) x hash_size so we can diff adjacent pixels
    resized = image.resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.asarray(resized, dtype=np.int16)

    diff = pixels[:, 1:] > pixels[:, :-1]  # bool array, shape (hash_size, hash_size)
    bits = diff.flatten()

    # pack bits into hex
    bit_string = "".join("1" if b else "0" for b in bits)
    return f"{int(bit_string, 2):0{len(bit_string) // 4}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Bit-level Hamming distance between two equal-length hex hashes."""
    if len(hash_a) != len(hash_b):
        raise ValueError("Hashes must be the same length to compare.")
    int_a = int(hash_a, 16)
    int_b = int(hash_b, 16)
    return bin(int_a ^ int_b).count("1")


def perceptual_similarity(hash_a: str, hash_b: str) -> float:
    """
    Convert Hamming distance to a 0..1 similarity score
    (1.0 = identical, 0.0 = maximally different).
    """
    bits = len(hash_a) * 4
    dist = hamming_distance(hash_a, hash_b)
    return 1.0 - (dist / bits)
