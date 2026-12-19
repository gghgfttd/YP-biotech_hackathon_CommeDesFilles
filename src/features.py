"""Sequence -> numeric representations, assembled from one module per feature group.

Import:   from features import features            # length, GC, k-mer frequencies (DataFrame)
          from features import onehot              # (N, max_len, 4) array for CNNs
          from features import structure_features  # RNAfold-based (needs `pip install ViennaRNA`)
          from features import build_features      # several groups at once, one DataFrame
Run:      python src/features.py                   # build and save data/features/train_features.parquet
          python src/features.py --groups kmer pos motif struct --ks 1 2 3 4 5 6

Every representation takes only sequences. Each row depends only on its own sequence, so
all of them can be computed before any train/validation split without leakage.

Groups and their column prefixes -- pass `--groups` / `groups=` to switch them on and off
without touching anything else:

    kmer    length, gc, k{k}_*   composition          src/feat_kmer.py
    pos     pos_*                position of bases    src/feat_pos.py
    motif   motif_*              IRES motifs          src/feat_motif.py
    struct  struct_*             folded structure     src/feat_struct.py  (needs ViennaRNA)

`struct` is left out of DEFAULT_GROUPS because it needs ViennaRNA and is the slow one.
The checks for all of this live in tests/test_features.py.
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

try:  # imported as `src.features` (notebooks) or as top-level `features` (src/ on sys.path)
    from .feat_common import ALPHABET, N_WINDOWS, _comp, _encode, _window_bounds
    from .feat_kmer import features, kmer_names, onehot, onehot_to_seq
    from .feat_motif import MOTIF_COLS, PYRIMIDINES, motif_features
    from .feat_pos import POS_NUC, positional_feature_names, positional_features
    from .feat_struct import (
        STRUCT_COLS,
        structure_features,
        structure_profile_features,
        structure_profile_names,
    )
except ImportError:
    from feat_common import ALPHABET, N_WINDOWS, _comp, _encode, _window_bounds
    from feat_kmer import features, kmer_names, onehot, onehot_to_seq
    from feat_motif import MOTIF_COLS, PYRIMIDINES, motif_features
    from feat_pos import POS_NUC, positional_feature_names, positional_features
    from feat_struct import (
        STRUCT_COLS,
        structure_features,
        structure_profile_features,
        structure_profile_names,
    )

#: group name -> builder. Every builder takes `sequences` first and keeps the row order.
FEATURE_GROUPS = {
    "kmer": features,
    "pos": positional_features,
    "motif": motif_features,
    "struct": structure_profile_features,
}

DEFAULT_GROUPS = ("kmer", "pos", "motif")

__all__ = [
    # shared primitives
    "ALPHABET", "N_WINDOWS",
    # assembly
    "FEATURE_GROUPS", "DEFAULT_GROUPS", "build_features",
    # kmer
    "features", "kmer_names", "onehot", "onehot_to_seq",
    # positional
    "POS_NUC", "positional_feature_names", "positional_features",
    # motif
    "MOTIF_COLS", "PYRIMIDINES", "motif_features",
    # structure
    "STRUCT_COLS", "structure_features",
    "structure_profile_features", "structure_profile_names",
]


def build_features(sequences: Iterable[str] | Sequence[str] | pd.Series,
                   groups: Sequence[str] = DEFAULT_GROUPS,
                   **kwargs) -> pd.DataFrame:
    """Concatenate the requested feature groups into one DataFrame, same row order as input.

    `groups` names keys of FEATURE_GROUPS. Extra keyword arguments (`ks`, `n_windows`,
    `n_jobs`, ...) are forwarded to whichever builders accept them and ignored by the
    rest, so `build_features(seqs, ks=(1, 2), n_jobs=4)` is fine for any group selection.
    If `sequences` is a pandas Series its index is kept; otherwise 0....n-1.
    """
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"unknown feature group(s) {unknown}; known: {sorted(FEATURE_GROUPS)}")
    if not groups:
        raise ValueError("no feature groups requested")

    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = pd.Series([str(s) for s in sequences], index=index, dtype=object)

    parts = []
    for name in groups:
        fn = FEATURE_GROUPS[name]
        accepted = set(inspect.signature(fn).parameters) - {"sequences"}
        parts.append(fn(seqs, **{k: v for k, v in kwargs.items() if k in accepted}))
    return pd.concat(parts, axis=1)


# ----------------------------------------------------------------------------- run
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(root / "data/raw/WinOmicsHack_YP_IRES_train.tsv"))
    ap.add_argument("--output", default=str(root / "data/features/train_features.parquet"))
    ap.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS),
                    choices=sorted(FEATURE_GROUPS))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--n-windows", type=int, default=N_WINDOWS)
    ap.add_argument("--n-jobs", type=int, default=2, help="processes for the struct group")
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (0 = all)")
    a = ap.parse_args()

    train = pd.read_csv(a.input, sep="\t")
    seqs = train.set_index("guid")["sequence"]  # index = guid
    if a.limit:
        seqs = seqs.iloc[: a.limit]
    print(f"train table: {train.shape[0]} rows, building {a.groups} for {len(seqs)}")

    parts = {g: build_features(seqs, groups=[g], ks=tuple(a.ks),
                               n_windows=a.n_windows, n_jobs=a.n_jobs) for g in a.groups}
    for g, part in parts.items():
        print(f"  {g:7s} {part.shape[1]:5d} columns")
    X = pd.concat(parts.values(), axis=1)

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        try:
            X.to_parquet(out)
        except ImportError:  # no pyarrow/fastparquet in this environment
            out = out.with_suffix(".csv")
            X.to_csv(out)
            print("  no parquet engine installed (`pip install pyarrow`), wrote CSV instead")
    else:
        X.to_csv(out)
    print(f"\ndone: {X.shape[0]} x {X.shape[1]} features -> {out}")
    print("run `pytest tests/test_features.py` to verify them against the raw table")
