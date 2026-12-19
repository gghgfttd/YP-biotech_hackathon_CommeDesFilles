"""Positional composition: WHERE the bases sit, not just how many there are.

Group prefix: `pos_`.

Three views of the same sequence, because they answer different questions:

* `pos_w{i}_*` -- `n_windows` equal fractions of the sequence. Scale-free, so a
  200-nt and a 900-nt IRES are comparable: "the C-rich part is in the last fifth".
* `pos_f{i}_*` -- fixed-width windows anchored at the 5' end.
* `pos_r{i}_*` -- fixed-width windows anchored at the 3' end, i.e. counted back
  from the start codon. Distances to the start codon matter in nucleotides, not
  in fractions, which is exactly what the relative windows cannot express.
* `pos_centroid_*` -- centre of mass of each base along the sequence, rescaled to
  [0, 1]; -1 when the base does not occur at all.

`pos_r0_*` is the window ENDING at the 3' end, `pos_r1_*` the one before it.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from .feat_common import ALPHABET, N_WINDOWS, _comp, _encode, _window_bounds
except ImportError:  # loaded as a top-level module (src/ on sys.path)
    from feat_common import ALPHABET, N_WINDOWS, _comp, _encode, _window_bounds

POS_NUC = tuple(ALPHABET)  # ("A", "C", "G", "T")

#: width in nt of the windows anchored at each end
ANCHOR_LEN = 50
#: how many anchored windows per end (so ANCHOR_LEN * N_ANCHOR nt are covered)
N_ANCHOR = 4


def positional_feature_names(n_windows: int = N_WINDOWS, n_anchor: int = N_ANCHOR) -> list[str]:
    """Column names of positional_features(), in the order it produces them."""
    names: list[str] = []
    for tag, count in (("w", n_windows), ("f", n_anchor), ("r", n_anchor)):
        for i in range(count):
            names += [f"pos_{tag}{i}_{nuc}" for nuc in POS_NUC] + [f"pos_{tag}{i}_gc"]
    names += [f"pos_centroid_{nuc}" for nuc in POS_NUC]
    return names


def positional_features(sequences: Iterable[str] | Sequence[str] | pd.Series,
                        n_windows: int = N_WINDOWS,
                        anchor_len: int = ANCHOR_LEN,
                        n_anchor: int = N_ANCHOR) -> pd.DataFrame:
    """Per-window base composition, same row order as input.

    `n_windows` relative windows, then `n_anchor` windows of `anchor_len` nt from
    the 5' end, then `n_anchor` from the 3' end, then one centroid per base.
    If `sequences` is a pandas Series its index is kept; otherwise 0....n-1.
    """
    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = [str(s) for s in sequences]

    cols = positional_feature_names(n_windows, n_anchor)
    X = np.zeros((len(seqs), len(cols)))
    for r, s in enumerate(seqs):
        codes = _encode(s)
        L = len(codes)
        row: list[float] = []

        for a, b in _window_bounds(L, n_windows):
            c = _comp(codes[a:b])
            row += [*c, c[1] + c[2]]

        for i in range(n_anchor):  # from the 5' end
            a = min(i * anchor_len, L)
            c = _comp(codes[a : min(a + anchor_len, L)])
            row += [*c, c[1] + c[2]]

        for i in range(n_anchor):  # back from the 3' end (towards the start codon)
            b = max(L - i * anchor_len, 0)
            c = _comp(codes[max(b - anchor_len, 0) : b])
            row += [*c, c[1] + c[2]]

        positions = np.arange(L)
        denom = max(L - 1, 1)
        for j in range(4):
            hit = positions[codes == j]
            row.append(hit.mean() / denom if hit.size else -1.0)

        X[r] = row
    return pd.DataFrame(X, columns=cols, index=index)
