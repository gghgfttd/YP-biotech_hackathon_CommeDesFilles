"""Shared primitives for every feature group: alphabet, encoding, windows, composition.

Nothing here touches the train table or any model -- these are pure functions of a
single sequence, so every feature group built on them is leakage-free by construction.
"""
from __future__ import annotations

import numpy as np

ALPHABET = "ACGT"
_LUT = np.full(256, -1, dtype=np.int8)
for _i, _c in enumerate(ALPHABET):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i
_LUT[ord("U")] = _LUT[ord("T")]  # RNA alphabet accepted
_LUT[ord("u")] = _LUT[ord("T")]

#: default number of equal-width windows used by the positional and structure profiles
N_WINDOWS = 10


def _encode(seq: str) -> np.ndarray:
    """String -> int8 array (A,C,G,T = 0..3; anything else = -1)."""
    return _LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def _window_bounds(length: int, n_windows: int) -> list[tuple[int, int]]:
    """Split [0, length) into `n_windows` near-equal half-open windows.

    Windows tile the sequence with no gaps and no overlap. For sequences shorter
    than `n_windows` some windows come out empty (start == end); callers treat an
    empty window as all-zero rather than as missing.
    """
    if n_windows <= 0:
        return []
    if length <= 0:
        return [(0, 0)] * n_windows
    edges = np.linspace(0, length, n_windows + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_windows)]


def _comp(codes: np.ndarray) -> np.ndarray:
    """Fractions of A, C, G, T in an encoded window (length-4 array).

    Divided by the window WIDTH, not by the number of valid bases, so non-ACGT
    characters pull every fraction down and the four values sum to <= 1.
    An empty window gives zeros.
    """
    if codes.size == 0:
        return np.zeros(4)
    return np.bincount(codes[codes >= 0], minlength=4)[:4] / codes.size
