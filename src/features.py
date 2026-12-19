"""Sequence -> numeric representations, with built-in checks against the train table.

Import:   from features import features            # length, GC, k-mer frequencies (DataFrame)
          from features import onehot              # (N, max_len, 4) array for CNNs
          from features import structure_features  # RNAfold-based (needs `pip install ViennaRNA`)
Run:      python src/features.py                   # build, CHECK against the train table, save
          python src/features.py --ks 1 2 3 4 5 6 --structure-n -1   # structure for all rows (~8 min, 2 cores)

Every representation takes only sequences. Each row depends only on its own sequence, so
all of them can be computed before any train/validation split without leakage.
"""
from __future__ import annotations

import argparse
import itertools
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

ALPHABET = "ACGT"
_LUT = np.full(256, -1, dtype=np.int8)
for _i, _c in enumerate(ALPHABET):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i
_LUT[ord("U")] = _LUT[ord("T")]  # RNA alphabet accepted
_LUT[ord("u")] = _LUT[ord("T")]

STRUCT_COLS = ["s_mfe", "s_mfe_per_nt", "s_paired_frac", "s_n_stems", "s_longest_stem",
               "sc_mfe", "sc_mfe_per_nt", "sc_paired_frac", "sc_n_stems", "sc_longest_stem"]


# ----------------------------------------------------------------------------- k-mers
def kmer_names(k: int) -> list[str]:
    """All k-mers in fixed (lexicographic) order: AA, AC, AG, ..."""
    return ["".join(p) for p in itertools.product(ALPHABET, repeat=k)]


def _encode(seq: str) -> np.ndarray:
    """String -> int8 array (A,C,G,T = 0..3; anything else = -1)."""
    return _LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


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
    If `sequences` is a pandas Series its index is kept; otherwise 0..n-1.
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


# ----------------------------------------------------------------------------- one-hot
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


# ----------------------------------------------------------------------------- structure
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


# ----------------------------------------------------------------------------- checks vs. the train table
def check_kmer_table(X: pd.DataFrame, train: pd.DataFrame, ks: Sequence[int]) -> None:
    """Compare X with the ORIGINAL train table: size, row order, and every value (recomputed from raw sequences)."""
    seqs = train["sequence"].tolist()
    n_cols = 2 + sum(4**k for k in ks)
    assert X.shape == (len(train), n_cols), f"shape {X.shape} != {(len(train), n_cols)}"
    assert (X.index.to_numpy() == train["guid"].to_numpy()).all(), "row order differs from train"
    assert (X["length"].to_numpy() == train["length"].to_numpy()).all(), "length != train.length"
    exp = np.zeros(X.shape)
    for r, s in enumerate(seqs):  # independent recomputation: plain Counter over substrings of the raw sequence
        L = len(s)
        exp[r, 0] = L
        exp[r, 1] = (s.count("G") + s.count("C")) / L
        pos = 2
        for k in ks:
            n = L - k + 1
            c = Counter(s[i : i + k] for i in range(n))
            exp[r, pos : pos + 4**k] = [c.get(m, 0) / n for m in kmer_names(k)]
            pos += 4**k
    diff = np.abs(X.to_numpy() - exp).max()
    assert diff < 1e-12, f"values differ from recomputation, max diff {diff}"
    print(f"  OK  shape {X.shape} | guid order == train | length == train.length | "
          f"all {X.size} values == recomputed from raw sequences (max diff {diff:.1e})")


def show_side_by_side(X: pd.DataFrame, train: pd.DataFrame, rows=(0, 1, -1)) -> None:
    """Print a few values from the new DataFrame next to the same values taken from the original sequences."""
    out = []
    for r in rows:
        s = train["sequence"].iloc[r]
        out.append({
            "row": r % len(train),
            "guid": train["guid"].iloc[r][:8],
            "length new": X["length"].iloc[r], "length train": train["length"].iloc[r],
            "gc new": round(X["gc"].iloc[r], 4), "gc raw": round((s.count("G") + s.count("C")) / len(s), 4),
            "k2_GG new": round(X["k2_GG"].iloc[r], 4),
            "k2_GG raw": round(sum(s[i : i + 2] == "GG" for i in range(len(s) - 1)) / (len(s) - 1), 4),
        })
    print(pd.DataFrame(out).to_string(index=False))


def check_onehot(O: np.ndarray, train: pd.DataFrame, max_len: int) -> None:
    assert O.shape == (len(train), max_len, 4), O.shape
    assert (O.sum(axis=(1, 2)) == np.minimum(train["length"].to_numpy(), max_len)).all(), "ones per row != length"
    for r, s in enumerate(train["sequence"]):  # decode every row back and compare with the original string
        assert onehot_to_seq(O[r]) == s[:max_len], f"row {r} decodes to a different sequence"
    print(f"  OK  shape {O.shape} | ones per row == length | all {len(train)} rows decode back to the original sequence")


def check_structure(S: pd.DataFrame, train: pd.DataFrame, n_direct: int = 8) -> None:
    import RNA

    n = len(S)
    assert list(S.columns) == STRUCT_COLS and S.shape[0] == n
    assert (S.index.to_numpy() == train["guid"].iloc[:n].to_numpy()).all(), "row order differs from train"
    assert not S.isna().any().any()
    assert (S["s_mfe"] <= 0).all() and S["s_paired_frac"].between(0, 1).all() and S["sc_paired_frac"].between(0, 1).all()
    for r in np.linspace(0, n - 1, min(n_direct, n)).astype(int):  # recompute straight from the raw train sequence
        s = train["sequence"].iloc[r].replace("T", "U")
        db, mfe = RNA.fold_compound(s).mfe()
        assert abs(S["s_mfe"].iloc[r] - mfe) < 1e-6, f"row {r}: s_mfe differs from direct RNAfold call"
        assert abs(S["s_paired_frac"].iloc[r] - 2 * db.count("(") / len(s)) < 1e-12
        md = RNA.md(); md.circ = 1
        assert abs(S["sc_mfe"].iloc[r] - RNA.fold_compound(s, md).mfe()[1]) < 1e-6
    print(f"  OK  shape {S.shape} | guid order == train | MFE and paired fraction == direct RNAfold on raw train "
          f"sequences ({min(n_direct, n)} rows) | value ranges sane")


# ----------------------------------------------------------------------------- run
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(root / "data/raw/WinOmicsHack_YP_IRES_train.tsv"))
    ap.add_argument("--output", default=str(root / "data/features/train_features.parquet"))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--structure-n", type=int, default=50,
                    help="rows to compute structure features for (-1 = all, 0 = skip)")
    a = ap.parse_args()
    ks = tuple(a.ks)

    train = pd.read_csv(a.input, sep="\t")
    seqs = train.set_index("guid")["sequence"]  # index = guid

    print(f"train table: {train.shape[0]} rows")
    print(f"\n[1] length, GC, k-mers {ks}")
    X = features(seqs, ks=ks)
    check_kmer_table(X, train, ks)
    show_side_by_side(X, train)

    print("\n[2] extended to k = 1..6")
    X6 = features(seqs, ks=(1, 2, 3, 4, 5, 6))
    check_kmer_table(X6, train, (1, 2, 3, 4, 5, 6))
    assert np.allclose(X6.iloc[:, : X.shape[1]].to_numpy(), X.to_numpy()) if ks == (1, 2, 3, 4) else True
    show_side_by_side(X6, train)

    print("\n[3] one-hot (for CNN)")
    O = onehot(seqs, max_len=1000)
    check_onehot(O, train, 1000)

    if a.structure_n != 0:
        m = len(train) if a.structure_n < 0 else min(a.structure_n, len(train))
        print(f"\n[4] RNAfold structure features, first {m} rows")
        S = structure_features(seqs.iloc[:m])
        check_structure(S, train)
        print(S.iloc[:3, :6].round(3).to_string())

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    X.to_parquet(out)
    print(f"\nsaved {X.shape[0]} x {X.shape[1]} table (k = {ks}) -> {out}")
    if a.structure_n != 0 and m == len(train):
        sp = out.with_name(out.stem + "_structure.parquet")
        S.to_parquet(sp)
        print(f"saved structure features -> {sp}")