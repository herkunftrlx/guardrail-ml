"""Feature extraction shared bit-for-bit with Rust src/features.rs."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

NUM_BUCKETS = 2048
HIDDEN1 = 48
HIDDEN2 = 24
LAYER_NORM_EPS = 1e-5

FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK_64 = (1 << 64) - 1


def fnv1a_64(data: bytes) -> int:
    """Computes standard 64-bit FNV-1a hash over UTF-8 bytes."""
    h = FNV_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & MASK_64
    return h


def _is_zero_width_or_bidi(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x200B <= cp <= 0x200D
        or cp == 0x2060
        or cp == 0xFEFF
        or 0x202A <= cp <= 0x202E
        or 0x2066 <= cp <= 0x2069
    )


def fold_turkish_safe(text: str) -> str:
    """Strips invisible chars and lowercases while mapping I/İ/ı -> i."""
    out: List[str] = []
    for ch in text:
        if _is_zero_width_or_bidi(ch):
            continue
        if ch in ("I", "İ", "ı"):
            out.append("i")
        else:
            out.append(ch.lower())
    return "".join(out)


def tokenize_alnum(folded: str) -> List[str]:
    """Splits on non-alphanumeric characters matching Rust char::is_alphanumeric."""
    tokens: List[str] = []
    cur: List[str] = []
    for ch in folded:
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur = []
    if cur:
        tokens.append("".join(cur))
    return tokens


def extract_sparse_features(text: str, num_buckets: int = NUM_BUCKETS) -> List[Tuple[int, float]]:
    """Returns sorted (bucket, l2_normalized_sublinear_tf) sparse features."""
    folded = fold_turkish_safe(text)
    tokens = tokenize_alnum(folded)
    counts: Dict[int, int] = {}

    def add_feat(feat: str) -> None:
        bucket = fnv1a_64(feat.encode("utf-8")) % num_buckets
        counts[bucket] = counts.get(bucket, 0) + 1

    for tok in tokens:
        add_feat(f"w:{tok}")
        padded = f"<{tok}>"
        p_len = len(padded)
        for n in (3, 4, 5):
            if p_len >= n:
                for i in range(p_len - n + 1):
                    add_feat(f"c:{padded[i:i + n]}")

    for i in range(len(tokens) - 1):
        add_feat(f"b:{tokens[i]}_{tokens[i + 1]}")

    if not counts:
        return []

    items: List[Tuple[int, float]] = []
    sq_sum = 0.0
    for bucket in sorted(counts.keys()):
        val = math.log1p(float(counts[bucket]))
        sq_sum += val * val
        items.append((bucket, val))

    norm = math.sqrt(sq_sum) + 1e-8
    return [(b, v / norm) for (b, v) in items]


def featurize_dense(text: str, num_buckets: int = NUM_BUCKETS) -> List[float]:
    """Returns dense float vector of length num_buckets."""
    vec = [0.0] * num_buckets
    for bucket, val in extract_sparse_features(text, num_buckets):
        vec[bucket] = val
    return vec
