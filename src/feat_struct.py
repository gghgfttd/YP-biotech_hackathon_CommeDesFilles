"""Secondary-structure features from RNAfold (needs `pip install ViennaRNA`).

Two generations live here on purpose:

* `structure_features` / `STRUCT_COLS` (`s_*`, `sc_*`) -- the original one-number-per-
  sequence summary. Kept unchanged so existing results stay reproducible, but note
  that `s_mfe` is almost a restatement of length: longer sequence, lower energy.
* `structure_profile_features` / `structure_profile_names` (`struct_*`) -- the profile
  version, which is what you should reach for. Everything is either a fraction, a
  per-nucleotide energy or a relative position, so length is divided out:
  - `struct_w{i}_paired`  -- paired-base fraction in window i of the global fold;
  - `struct_w{i}_mfe_nt`  -- energy per nt of window i folded on its own, i.e. how
    eagerly that stretch forms local structure;
  - hairpin geometry -- how many, loop sizes, stem lengths, and WHERE the biggest
    hairpin and the longest stem sit along the sequence.

Group prefix: `struct_`.
"""
from __future__ import annotations

from functools import partial
from multiprocessing import Pool
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from .feat_common import N_WINDOWS, _window_bounds
except ImportError:  # loaded as a top-level module (src/ on sys.path)
    from feat_common import N_WINDOWS, _window_bounds

STRUCT_COLS = ["s_mfe", "s_mfe_per_nt", "s_paired_frac", "s_n_stems", "s_longest_stem",
               "sc_mfe", "sc_mfe_per_nt", "sc_paired_frac", "sc_n_stems", "sc_longest_stem"]

#: windows shorter than this are not folded on their own (nothing can pair)
MIN_FOLD_LEN = 5

_PROFILE_GLOBALS = [
    "struct_mfe_per_nt", "struct_paired_frac", "struct_paired_cv",
    "struct_n_hairpins", "struct_hairpins_per_100nt", "struct_hairpins_5p_frac",
    "struct_loop_mean", "struct_loop_max", "struct_stem_mean", "struct_stem_max",
    "struct_biggest_hairpin_rel", "struct_longest_stem_rel",
    "struct_mfe_nt_min", "struct_mfe_nt_max", "struct_mfe_nt_range",
]


# ----------------------------------------------------------------------------- dot-bracket parsing
def _stems(db: str) -> tuple[int, int, int]:
    """From a dot-bracket string: (number of base pairs, number of stems, longest stem)."""
    st, pairs = [], []
    for i, c in enumerate(db):
        if c == "(":
            st.append(i)
        elif c == ")":
            pairs.append((st.pop(), i))
    pairs.sort()
    n_stems = longest = run = 0
    prev = None
    for p in pairs:
        if prev is not None and p[0] == prev[0] + 1 and p[1] == prev[1] - 1:
            run += 1
        else:
            n_stems += 1
            run = 1
        longest = max(longest, run)
        prev = p
    return len(pairs), n_stems, longest


def _pair_table(db: str) -> list[int]:
    """Partner index of every position in a dot-bracket string, -1 if unpaired."""
    st: list[int] = []
    pt = [-1] * len(db)
    for i, c in enumerate(db):
        if c == "(":
            st.append(i)
        elif c == ")":
            j = st.pop()
            pt[j], pt[i] = i, j
    return pt


def _hairpins(db: str) -> list[tuple[int, int, int]]:
    """Hairpin loops in a dot-bracket string: (loop start, loop length, stem length).

    A hairpin is an innermost pair -- one whose interior is all dots. `stem length`
    counts the consecutive stacked pairs closing it, walking outwards.
    """
    pt = _pair_table(db)
    out: list[tuple[int, int, int]] = []
    n = len(db)
    for i in range(n):
        j = pt[i]
        if j <= i:
            continue
        inner = db[i + 1 : j]
        if "(" in inner or ")" in inner:
            continue  # not innermost: encloses another pair
        run, a, b = 1, i, j
        while a - 1 >= 0 and b + 1 < n and pt[a - 1] == b + 1:
            a, b, run = a - 1, b + 1, run + 1
        out.append((i + 1, j - i - 1, run))
    return out


# ----------------------------------------------------------------------------- whole-sequence summary (original)
def _struct_one(seq: str) -> list[float]:
    import RNA  # ViennaRNA

    s = seq.upper().replace("T", "U")
    L = len(s)
    db, mfe = RNA.fold_compound(s).mfe()
    md = RNA.md()
    md.circ = 1  # circular folding, as for circRNA
    dbc, mfec = RNA.fold_compound(s, md).mfe()
    n, ns, lg = _stems(db)
    nc, nsc, lgc = _stems(dbc)
    return [mfe, mfe / L, 2 * n / L, ns, lg, mfec, mfec / L, 2 * nc / L, nsc, lgc]


def structure_features(sequences: Iterable[str] | Sequence[str] | pd.Series, n_jobs: int = 2) -> pd.DataFrame:
    """Minimum-free-energy structure features (linear `s_*` and circular `sc_*`), same row order as input.

    ~0.7 s per 600-nt sequence per core. Ensemble (partition function) features are not included (3x slower).
    """
    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = [str(s) for s in sequences]
    if n_jobs > 1 and len(seqs) > 20:
        with Pool(n_jobs) as p:
            rows = p.map(_struct_one, seqs, chunksize=10)  # map keeps input order
    else:
        rows = [_struct_one(s) for s in seqs]
    return pd.DataFrame(rows, columns=STRUCT_COLS, index=index)


# ----------------------------------------------------------------------------- windowed profile
def structure_profile_names(n_windows: int = N_WINDOWS) -> list[str]:
    """Column names of structure_profile_features(), in the order it produces them."""
    return ([f"struct_w{i}_paired" for i in range(n_windows)]
            + [f"struct_w{i}_mfe_nt" for i in range(n_windows)]
            + list(_PROFILE_GLOBALS))


def _struct_profile_one(seq: str, n_windows: int = N_WINDOWS) -> list[float]:
    """One global fold for the pairing profile, plus one local fold per window."""
    import RNA  # ViennaRNA

    s = seq.upper().replace("T", "U")
    L = len(s)
    if L == 0:
        return [0.0] * len(structure_profile_names(n_windows))

    db, mfe = RNA.fold_compound(s).mfe()
    chars = np.frombuffer(db.encode("ascii"), dtype=np.uint8)
    paired = (chars == ord("(")) | (chars == ord(")"))
    bounds = _window_bounds(L, n_windows)

    w_paired, w_mfe = [], []
    for a, b in bounds:
        w_paired.append(float(paired[a:b].mean()) if b > a else 0.0)
        sub = s[a:b]
        w_mfe.append(RNA.fold_compound(sub).mfe()[1] / len(sub) if len(sub) >= MIN_FOLD_LEN else 0.0)

    hp = _hairpins(db)
    loops = [n for _, n, _ in hp]
    stems = [k for _, _, k in hp]
    denom = max(L - 1, 1)
    mid = L / 2
    if hp:
        biggest = max(hp, key=lambda h: (h[1], -h[0]))
        longest = max(hp, key=lambda h: (h[2], -h[0]))
        hp_stats = [
            float(len(hp)), 100.0 * len(hp) / L,
            sum(1 for start, _, _ in hp if start < mid) / len(hp),
            float(np.mean(loops)), float(max(loops)),
            float(np.mean(stems)), float(max(stems)),
            biggest[0] / denom, longest[0] / denom,
        ]
    else:
        hp_stats = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0]

    pf = float(paired.mean())
    globals_ = ([mfe / L, pf, float(np.std(w_paired) / np.mean(w_paired)) if np.mean(w_paired) else 0.0]
                + hp_stats
                + [min(w_mfe), max(w_mfe), max(w_mfe) - min(w_mfe)])
    return w_paired + w_mfe + globals_


def structure_profile_features(sequences: Iterable[str] | Sequence[str] | pd.Series,
                               n_windows: int = N_WINDOWS, n_jobs: int = 2) -> pd.DataFrame:
    """Windowed structure profile (`struct_*`), same row order as input.

    Costs about the same as structure_features: one global fold dominates, the
    per-window folds are short and cheap. If `sequences` is a pandas Series its
    index is kept; otherwise 0....n-1.
    """
    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = [str(s) for s in sequences]
    worker = partial(_struct_profile_one, n_windows=n_windows)
    if n_jobs > 1 and len(seqs) > 20:
        with Pool(n_jobs) as p:
            rows = p.map(worker, seqs, chunksize=10)  # map keeps input order
    else:
        rows = [worker(s) for s in seqs]
    return pd.DataFrame(rows, columns=structure_profile_names(n_windows), index=index)
