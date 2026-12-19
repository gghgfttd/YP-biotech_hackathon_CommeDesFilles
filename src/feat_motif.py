"""IRES-specific sequence motifs turned into numbers.

Group prefix: `motif_`.

These are the elements a virologist names when describing a picornaviral IRES, so
this module is the natural place to add whatever the biologist dictates next:

* poly-C tract -- its length, where it starts, how far it ends from the 3' end;
* polypyrimidine tract (PPT, runs of C/U) -- same, plus how many long ones there are;
* the Yn-Xm-AUG arrangement -- a PPT followed by an AUG a short spacer downstream,
  the classic type-I/II IRES signature; the spacer length itself is a feature;
* AUG bookkeeping -- how many, and how far the last one is from the 3' end;
* homopolymer runs and GNRA tetraloop counts.

Distances are in nucleotides from the 3' end, which is the proxy for the start
codon here. Every "where is it" column is -1 when the motif does not occur, so a
tree model can split "absent" away from any real position.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from .feat_common import _encode
except ImportError:  # loaded as a top-level module (src/ on sys.path)
    from feat_common import _encode

PYRIMIDINES = "CT"  # C and T/U -- the pyrimidines, in the ALPHABET's DNA spelling
_PYR_CODES = (1, 3)

#: a PPT this long or longer counts towards motif_n_ppt8
PPT_MIN = 8
#: a C-run this long or longer counts towards motif_n_polyc5
POLYC_MIN = 5
#: spacer (nt) between the end of a PPT and an AUG that still counts as Yn-Xm-AUG
SPACER_RANGE = (10, 30)

MOTIF_COLS = [
    "motif_polyc_max", "motif_polyc_max_rel", "motif_polyc_start_rel",
    "motif_polyc_dist3", "motif_n_polyc5",
    "motif_ppt_max", "motif_ppt_max_rel", "motif_ppt_start_rel",
    "motif_ppt_dist3", "motif_n_ppt8",
    "motif_pyr_frac", "motif_pyr_frac_last100",
    "motif_polya_max", "motif_polyg_max", "motif_polyu_max",
    "motif_n_aug", "motif_n_aug_per_100nt", "motif_aug_dist3", "motif_first_aug_rel",
    "motif_has_yn_xm_aug", "motif_yn_aug_spacer",
    "motif_n_gnra", "motif_n_gnra_per_100nt",
]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True in a boolean mask, as (start, length), left to right."""
    if mask.size == 0 or not mask.any():
        return []
    d = np.diff(mask.astype(np.int8))
    starts = (np.nonzero(d == 1)[0] + 1).tolist()
    ends = (np.nonzero(d == -1)[0] + 1).tolist()
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(int(mask.size))
    return [(int(a), int(b - a)) for a, b in zip(starts, ends)]


def _tract_stats(runs: list[tuple[int, int]], length: int, min_len: int) -> list[float]:
    """(max length, max/L, relative start of the longest, nt from its end to 3', n runs >= min_len)."""
    n_long = float(sum(1 for _, n in runs if n >= min_len))
    if not runs:
        return [0.0, 0.0, -1.0, -1.0, n_long]
    start, best = max(runs, key=lambda r: (r[1], -r[0]))
    denom = max(length - 1, 1)
    return [float(best), best / length if length else 0.0,
            start / denom, float(length - (start + best)), n_long]


def _find_triplet(codes: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """Start positions of an exact 3-mer in an encoded sequence."""
    if codes.size < 3:
        return np.empty(0, dtype=np.int64)
    return np.nonzero((codes[:-2] == a) & (codes[1:-1] == b) & (codes[2:] == c))[0]


def _count_gnra(codes: np.ndarray) -> int:
    """GNRA tetraloops: G, any base, a purine (A/G), A."""
    if codes.size < 4:
        return 0
    hit = (codes[:-3] == 2) & np.isin(codes[2:-1], (0, 2)) & (codes[3:] == 0)
    return int(hit.sum())


def _motif_one(codes: np.ndarray) -> list[float]:
    """All MOTIF_COLS values for one encoded sequence."""
    L = int(codes.size)
    denom = max(L - 1, 1)
    is_pyr = np.isin(codes, _PYR_CODES)

    row = _tract_stats(_runs(codes == 1), L, POLYC_MIN)          # poly-C
    ppt_runs = _runs(is_pyr)
    row += _tract_stats(ppt_runs, L, PPT_MIN)                     # polypyrimidine tract

    row.append(is_pyr.sum() / L if L else 0.0)
    tail = is_pyr[-100:]
    row.append(tail.mean() if tail.size else 0.0)

    for code in (0, 2, 3):  # longest A / G / U run
        runs = _runs(codes == code)
        row.append(float(max((n for _, n in runs), default=0)))

    aug = _find_triplet(codes, 0, 3, 2)  # A-U-G, i.e. A-T-G in DNA spelling
    row.append(float(aug.size))
    row.append(100.0 * aug.size / L if L else 0.0)
    row.append(float(L - (aug[-1] + 3)) if aug.size else -1.0)
    row.append(aug[0] / denom if aug.size else -1.0)

    lo, hi = SPACER_RANGE
    spacers = [int(p - (start + n)) for start, n in ppt_runs if n >= PPT_MIN
               for p in aug if lo <= p - (start + n) <= hi]
    row.append(1.0 if spacers else 0.0)
    row.append(float(min(spacers)) if spacers else -1.0)

    n_gnra = _count_gnra(codes)
    row.append(float(n_gnra))
    row.append(100.0 * n_gnra / L if L else 0.0)
    return row


def motif_features(sequences: Iterable[str] | Sequence[str] | pd.Series) -> pd.DataFrame:
    """IRES motif features, one row per sequence, same row order as input.

    If `sequences` is a pandas Series its index is kept; otherwise 0....n-1.
    """
    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = [str(s) for s in sequences]
    X = np.zeros((len(seqs), len(MOTIF_COLS)))
    for r, s in enumerate(seqs):
        X[r] = _motif_one(_encode(s))
    return pd.DataFrame(X, columns=MOTIF_COLS, index=index)
