"""Composition features: length, GC, k-mer frequencies, and the one-hot encoding for CNNs.

Group prefix: `k{k}_` (plus the two unprefixed legacy columns `length` and `gc`).

These see WHAT a sequence is made of, not WHERE it sits -- for position use
feat_pos, for order use `onehot` and a convolutional model.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from .feat_common import ALPHABET, _encode
except ImportError:  # loaded as a top-level module (src/ on sys.path)
    from feat_common import ALPHABET, _encode


def kmer_names(k: int) -> list[str]:
    """All k-mers in fixed (lexicographic) order: AA, AC, AG, ..."""
    return ["".join(p) for p in itertools.product(ALPHABET, repeat=k)]


def _kmer_freqs(codes: np.ndarray, k: int) -> np.ndarray:
    """Frequencies of all 4**k k-mers; windows containing non-ACGT are skipped."""
    out = np.zeros(4**k)
    n = len(codes) - k + 1
    if n <= 0:
        return out
    idx = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    for j in range(k):
        col = codes[j : j + n]
        valid &= col >= 0
        idx = idx * 4 + np.where(col >= 0, col, 0)
    idx = idx[valid]
    if idx.size == 0:
        return out
    return np.bincount(idx, minlength=4**k) / idx.size


def features(sequences: Iterable[str] | Sequence[str] | pd.Series,
             ks: Sequence[int] = (1, 2, 3, 4)) -> pd.DataFrame:
    """Return DataFrame [len(sequences) x (2 + sum(4**k))], same row order as input.

    Columns: length, gc, then k{k}_{kmer} frequencies for each k in ks.
    If `sequences` is a pandas Series its index is kept; otherwise 0....n-1.
    """
    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = [str(s) for s in sequences]

    cols = ["length", "gc"] + [f"k{k}_{m}" for k in ks for m in kmer_names(k)]
    X = np.zeros((len(seqs), len(cols)))
    for r, s in enumerate(seqs):
        codes = _encode(s)
        L = len(s)
        X[r, 0] = L
        X[r, 1] = np.isin(codes, (1, 2)).sum() / L if L else 0.0  # C=1, G=2
        pos = 2
        for k in ks:
            X[r, pos : pos + 4**k] = _kmer_freqs(codes, k)
            pos += 4**k
    return pd.DataFrame(X, columns=cols, index=index)


def onehot(sequences: Iterable[str] | Sequence[str] | pd.Series, max_len: int = 1000) -> np.ndarray:
    """(N, max_len, 4) uint8; A,C,G,T -> channels 0..3; zero padding at the end; longer seqs are cropped."""
    seqs = [str(s) for s in sequences]
    O = np.zeros((len(seqs), max_len, 4), dtype=np.uint8)
    for r, s in enumerate(seqs):
        c = _encode(s)[:max_len]
        pos = np.nonzero(c >= 0)[0]
        O[r, pos, c[pos]] = 1
    return O


def onehot_to_seq(row: np.ndarray) -> str:
    """Inverse of onehot() for one row (used for checking)."""
    keep = row.sum(axis=1) == 1
    return "".join(ALPHABET[i] for i in row[keep].argmax(axis=1))
