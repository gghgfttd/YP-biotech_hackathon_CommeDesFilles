"""Tests for src.features and the feat_* group modules.

Runs standalone (`python tests/test_features.py`) and under pytest.

Two kinds of test live here:

* toy sequences -- hand-computed expectations, no data file needed;
* the real table -- the `check_*` helpers that used to be the `__main__` block of
  src/features.py. They recompute every k-mer frequency with a plain `Counter`
  over the raw strings and decode every one-hot row back to its sequence, i.e.
  they re-derive the features by a different route instead of trusting the fast
  vectorised one. Skipped when the table (or ViennaRNA) is missing.
"""

import importlib.util
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TRAIN_TSV
from src.feat_common import _comp, _encode, _window_bounds
from src.feat_motif import _count_gnra, _runs
from src.feat_struct import _hairpins, _stems, _struct_profile_one
from src.features import (
    DEFAULT_GROUPS,
    FEATURE_GROUPS,
    MOTIF_COLS,
    STRUCT_COLS,
    build_features,
    features,
    kmer_names,
    motif_features,
    onehot,
    onehot_to_seq,
    positional_feature_names,
    positional_features,
    structure_features,
    structure_profile_features,
    structure_profile_names,
)

HAS_TRAIN = TRAIN_TSV.exists()
HAS_RNA = importlib.util.find_spec("RNA") is not None

needs_train = pytest.mark.skipif(not HAS_TRAIN, reason=f"train table not found at {TRAIN_TSV}")
needs_rna = pytest.mark.skipif(not HAS_RNA, reason="ViennaRNA not installed (pip install ViennaRNA)")


@lru_cache(maxsize=1)
def load_raw_train() -> pd.DataFrame:
    """The raw TSV, exactly as on disk: guid stays a column, row order untouched."""
    return pd.read_csv(TRAIN_TSV, sep="\t")


def train_sequences() -> pd.Series:
    """Sequences indexed by guid, the way features() is meant to be called."""
    return load_raw_train().set_index("guid")["sequence"]


# ============================================================================= checks vs. the train table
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


# ============================================================================= toy: shared primitives
def test_window_bounds_tile_the_sequence():
    b = _window_bounds(100, 10)
    assert len(b) == 10
    assert b[0][0] == 0 and b[-1][1] == 100
    assert all(b[i][1] == b[i + 1][0] for i in range(9)), "windows must not gap or overlap"
    assert sum(e - s for s, e in b) == 100
    print("  ok: 10 windows tile 100 nt with no gaps")


def test_window_bounds_handles_short_and_empty():
    assert _window_bounds(0, 3) == [(0, 0)] * 3
    assert _window_bounds(3, 10)[-1] == (3, 3)
    assert sum(e - s for s, e in _window_bounds(7, 10)) == 7
    print("  ok: sequences shorter than the window count give empty windows, not errors")


def test_comp_divides_by_window_width():
    assert _comp(_encode("ACGT")).tolist() == [0.25, 0.25, 0.25, 0.25]
    assert _comp(_encode("AANN")).tolist() == [0.5, 0.0, 0.0, 0.0], "non-ACGT must not be dropped from the denominator"
    assert _comp(_encode("")).tolist() == [0.0] * 4
    print("  ok: composition is per window width and tolerates N")


def test_encode_accepts_rna_and_lowercase():
    assert _encode("ACGT").tolist() == [0, 1, 2, 3]
    assert _encode("acgu").tolist() == [0, 1, 2, 3]
    assert _encode("NX-").tolist() == [-1, -1, -1]
    print("  ok: U == T, lowercase == uppercase, anything else == -1")


# ============================================================================= toy: k-mers and one-hot
def test_kmer_names_are_lexicographic():
    assert kmer_names(1) == list("ACGT")
    assert kmer_names(2)[:5] == ["AA", "AC", "AG", "AT", "CA"]
    assert len(kmer_names(3)) == 64
    print("  ok: k-mer column order is fixed and lexicographic")


def test_features_toy_values():
    X = features(["AACCGGTT"], ks=(1, 2))
    assert X["length"].iloc[0] == 8
    assert X["gc"].iloc[0] == 0.5
    assert X["k1_A"].iloc[0] == 0.25
    assert X["k2_AC"].iloc[0] == pytest.approx(1 / 7), "7 dinucleotide windows in an 8-mer"
    assert X["k2_AA"].iloc[0] == pytest.approx(1 / 7)
    assert X.filter(like="k2_").sum(axis=1).iloc[0] == pytest.approx(1.0)
    print("  ok: length, gc and k-mer frequencies on AACCGGTT")


def test_features_keeps_series_index():
    s = pd.Series(["ACGT", "GGCC"], index=["a", "b"])
    assert features(s, ks=(1,)).index.tolist() == ["a", "b"]
    assert features(["ACGT"], ks=(1,)).index.tolist() == [0]
    print("  ok: a Series index is kept, a plain list gets 0..n-1")


def test_onehot_roundtrip_and_padding():
    O = onehot(["ACGT", "AC"], max_len=6)
    assert O.shape == (2, 6, 4)
    assert O.sum(axis=(1, 2)).tolist() == [4, 2], "padding must be all zeros"
    assert onehot_to_seq(O[0]) == "ACGT"
    assert onehot_to_seq(O[1]) == "AC"
    assert onehot_to_seq(onehot(["ACGTACGT"], max_len=4)[0]) == "ACGT", "longer sequences are cropped"
    print("  ok: one-hot pads with zeros, crops, and decodes back")


# ============================================================================= toy: positional
def test_positional_windows_locate_the_c_block():
    X = positional_features([("A" * 50) + ("C" * 50)], n_windows=10)
    assert X["pos_w0_A"].iloc[0] == 1.0 and X["pos_w4_A"].iloc[0] == 1.0
    assert X["pos_w5_C"].iloc[0] == 1.0 and X["pos_w9_C"].iloc[0] == 1.0
    assert X["pos_w0_gc"].iloc[0] == 0.0 and X["pos_w9_gc"].iloc[0] == 1.0
    print("  ok: relative windows show WHERE the C block is, not just that it exists")


def test_positional_anchors_read_from_both_ends():
    X = positional_features([("A" * 50) + ("C" * 50)], n_windows=10, anchor_len=50, n_anchor=4)
    assert X["pos_f0_A"].iloc[0] == 1.0, "first 50 nt from the 5' end are all A"
    assert X["pos_f1_C"].iloc[0] == 1.0
    assert X["pos_r0_C"].iloc[0] == 1.0, "last 50 nt before the start codon are all C"
    assert X["pos_r1_A"].iloc[0] == 1.0
    assert X.filter(like="pos_f2_").iloc[0].sum() == 0.0, "windows past the end are empty, not recycled"
    print("  ok: 5' anchors and 3' anchors see opposite ends in nucleotides, not fractions")


def test_positional_centroid_and_missing_base():
    X = positional_features([("A" * 50) + ("C" * 50)])
    assert X["pos_centroid_A"].iloc[0] == pytest.approx(24.5 / 99)
    assert X["pos_centroid_C"].iloc[0] == pytest.approx(74.5 / 99)
    assert X["pos_centroid_G"].iloc[0] == -1.0, "an absent base is -1, not 0"
    print("  ok: centroids place each base, -1 marks absence")


def test_positional_names_match_columns():
    X = positional_features(["ACGT" * 30], n_windows=6, n_anchor=2)
    assert list(X.columns) == positional_feature_names(6, 2)
    assert all(c.startswith("pos_") for c in X.columns), "group prefix must be pos_"
    print(f"  ok: {len(X.columns)} pos_ columns, names match positional_feature_names()")


# ============================================================================= toy: motifs
def test_runs_finds_maximal_runs():
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert _runs(m) == [(0, 2), (3, 3), (8, 1)]
    assert _runs(np.ones(4, dtype=bool)) == [(0, 4)]
    assert _runs(np.zeros(4, dtype=bool)) == []
    assert _runs(np.array([], dtype=bool)) == []
    print("  ok: runs at the edges and in the middle are all found")


def test_motif_polyc_and_ppt():
    seq = "GGG" + "C" * 10 + "A" * 15 + "ATG" + "GGG"  # L = 34
    X = motif_features([seq])
    assert X["motif_polyc_max"].iloc[0] == 10
    assert X["motif_polyc_start_rel"].iloc[0] == pytest.approx(3 / 33)
    assert X["motif_polyc_dist3"].iloc[0] == 34 - 13, "nt from the end of the tract to the 3' end"
    assert X["motif_n_polyc5"].iloc[0] == 1
    assert X["motif_ppt_max"].iloc[0] == 10, "the C tract is also the longest pyrimidine tract"
    assert X["motif_n_ppt8"].iloc[0] == 1
    print("  ok: poly-C tract length, position and distance to the 3' end")


def test_motif_yn_xm_aug_spacer():
    seq = "GGG" + "C" * 10 + "A" * 15 + "ATG" + "GGG"
    X = motif_features([seq])
    assert X["motif_n_aug"].iloc[0] == 1
    assert X["motif_has_yn_xm_aug"].iloc[0] == 1.0
    assert X["motif_yn_aug_spacer"].iloc[0] == 15, "AUG at 28, pyrimidine tract ends at 13"
    no_aug = motif_features(["GGG" + "C" * 10 + "A" * 15])
    assert no_aug["motif_has_yn_xm_aug"].iloc[0] == 0.0
    assert no_aug["motif_yn_aug_spacer"].iloc[0] == -1.0
    assert no_aug["motif_aug_dist3"].iloc[0] == -1.0
    print("  ok: the Yn-Xm-AUG spacer is measured, and absence is -1")


def test_motif_homopolymers_and_gnra():
    X = motif_features(["AAGCAAGG"])
    assert X["motif_polya_max"].iloc[0] == 2
    assert X["motif_polyg_max"].iloc[0] == 2
    assert _count_gnra(_encode("AAGCAAGG")) == 1, "GCAA at position 2"
    assert _count_gnra(_encode("GAAA")) == 1
    assert _count_gnra(_encode("GCCC")) == 0, "third base must be a purine, fourth an A"
    print("  ok: homopolymer runs and GNRA tetraloops")


def test_motif_columns_and_empty_sequence():
    X = motif_features(["", "ACGT"])
    assert list(X.columns) == MOTIF_COLS
    assert all(c.startswith("motif_") for c in X.columns)
    assert not X.isna().any().any(), "an empty sequence must give numbers, not NaN"
    print(f"  ok: {len(MOTIF_COLS)} motif_ columns, empty sequences handled")


# ============================================================================= toy: structure parsing
def test_stems_on_dot_bracket():
    assert _stems("((((....))))") == (4, 1, 4)
    assert _stems("((...))..((..))") == (4, 2, 2)
    assert _stems("........") == (0, 0, 0)
    print("  ok: base pairs, stem count and longest stem from dot-bracket")


def test_hairpins_on_dot_bracket():
    assert _hairpins("((((....))))") == [(4, 4, 4)], "loop starts at 4, is 4 nt, closed by a 4-pair stem"
    assert _hairpins("((...))..((..))") == [(2, 3, 2), (11, 2, 2)]
    assert _hairpins("........") == []
    print("  ok: hairpin loop position, loop size and stem length")


def test_hairpins_ignores_outer_pairs():
    # one multiloop-like arrangement: the outer pair encloses two hairpins and is not one itself
    hp = _hairpins("(((...))((...)))")
    assert len(hp) == 2, f"only the two innermost pairs are hairpins, got {hp}"
    print("  ok: an enclosing pair is not counted as a hairpin")


@needs_rna
def test_structure_profile_toy():
    n_windows = 5
    row = _struct_profile_one("GGGGAAAACCCC" * 5, n_windows=n_windows)
    names = structure_profile_names(n_windows)
    assert len(row) == len(names)
    prof = dict(zip(names, row))
    assert 0.0 <= prof["struct_paired_frac"] <= 1.0
    assert all(0.0 <= prof[f"struct_w{i}_paired"] <= 1.0 for i in range(n_windows))
    assert all(prof[f"struct_w{i}_mfe_nt"] <= 0.0 for i in range(n_windows)), "energies are <= 0"
    assert prof["struct_mfe_per_nt"] < 0.0, "a G/C-rich repeat must fold"
    assert prof["struct_n_hairpins"] >= 1
    print(f"  ok: {len(names)} struct_ values, paired fractions in [0, 1], hairpins found")


@needs_rna
def test_structure_profile_is_not_just_length():
    """The point of the profile: unlike s_mfe it does not simply track length."""
    short, long_ = "GCGCGCGCAAAAGCGCGCGC", "GCGCGCGCAAAAGCGCGCGC" * 4
    a = structure_profile_features([short, long_], n_windows=5, n_jobs=1)
    assert a["struct_mfe_per_nt"].iloc[0] == pytest.approx(a["struct_mfe_per_nt"].iloc[1], abs=0.5), \
        "per-nt energy of a repeated motif should barely change when the motif repeats"
    print("  ok: per-nt energy is length-normalised")


# ============================================================================= toy: assembly
def test_feature_groups_registry():
    assert set(FEATURE_GROUPS) == {"kmer", "pos", "motif", "struct"}
    assert "struct" not in DEFAULT_GROUPS, "the slow, ViennaRNA-dependent group is opt-in"
    print(f"  ok: groups {sorted(FEATURE_GROUPS)}, default {DEFAULT_GROUPS}")


def test_build_features_concatenates_groups():
    seqs = pd.Series(["ACGT" * 40, "GGCC" * 40], index=["a", "b"])
    X = build_features(seqs, groups=("kmer", "pos", "motif"), ks=(1, 2))
    kmer = features(seqs, ks=(1, 2))
    assert X.shape[1] == kmer.shape[1] + positional_features(seqs).shape[1] + len(MOTIF_COLS)
    assert X.index.tolist() == ["a", "b"]
    assert X.columns.is_unique, "groups must not collide on column names"
    assert np.allclose(X[kmer.columns].to_numpy(), kmer.to_numpy()), "a group's values must not change when combined"
    print(f"  ok: build_features -> {X.shape[1]} columns, groups keep their own values")


def test_build_features_group_selection_and_errors():
    seqs = ["ACGT" * 40]
    assert list(build_features(seqs, groups=("motif",)).columns) == MOTIF_COLS
    only_pos = build_features(seqs, groups=["pos"], n_windows=4)
    assert list(only_pos.columns) == positional_feature_names(4)
    with pytest.raises(ValueError, match="unknown feature group"):
        build_features(seqs, groups=("nope",))
    with pytest.raises(ValueError, match="no feature groups"):
        build_features(seqs, groups=())
    print("  ok: groups can be switched on and off; unknown names raise")


def test_build_features_forwards_only_accepted_kwargs():
    """`ks` means nothing to the motif group and must not blow it up."""
    X = build_features(["ACGT" * 40], groups=("motif", "pos"), ks=(1, 2, 3), n_jobs=1, n_windows=3)
    assert list(X.columns) == MOTIF_COLS + positional_feature_names(3)
    print("  ok: kwargs reach the builders that accept them and are ignored by the others")


def test_legacy_import_path_still_works():
    """The colleague's `from features import features` must keep working."""
    src = str(Path(__file__).resolve().parents[1] / "src")
    sys.path.insert(0, src)
    try:
        for mod in [m for m in list(sys.modules) if m in {"features", "feat_kmer"}]:
            del sys.modules[mod]
        import features as flat

        assert flat.features(["ACGT"], ks=(1,))["gc"].iloc[0] == 0.5
        for name in ("features", "build_features", "onehot", "positional_features",
                     "motif_features", "structure_profile_features"):
            assert callable(getattr(flat, name)), f"{name} is not re-exported"
            assert name in flat.__all__, f"{name} missing from __all__"
    finally:
        sys.path.remove(src)
    print("  ok: flat `import features` re-exports every public builder")


# ============================================================================= the real train table
@needs_train
def test_kmer_table_matches_raw_sequences():
    train = load_raw_train()
    ks = (1, 2, 3, 4)
    X = features(train_sequences(), ks=ks)
    check_kmer_table(X, train, ks)
    show_side_by_side(X, train)


@needs_train
def test_kmer_table_extends_to_k6_consistently():
    train = load_raw_train()
    X = features(train_sequences(), ks=(1, 2, 3, 4))
    X6 = features(train_sequences(), ks=(1, 2, 3, 4, 5, 6))
    check_kmer_table(X6, train, (1, 2, 3, 4, 5, 6))
    assert np.allclose(X6.iloc[:, : X.shape[1]].to_numpy(), X.to_numpy()), \
        "adding k=5,6 must not change the k=1..4 columns"
    show_side_by_side(X6, train)


@needs_train
def test_onehot_decodes_back_to_every_train_sequence():
    train = load_raw_train()
    O = onehot(train_sequences(), max_len=1000)
    check_onehot(O, train, 1000)


@needs_train
def test_positional_features_on_train():
    seqs = train_sequences()
    X = positional_features(seqs)
    assert len(X) == len(seqs) and X.index.equals(seqs.index)
    assert not X.isna().any().any()
    frac = X.filter(regex=r"pos_[wfr]\d+_[ACGT]$")
    assert frac.to_numpy().min() >= 0.0 and frac.to_numpy().max() <= 1.0
    for w in ("w0", "w5", "w9"):
        s = X[[f"pos_{w}_{n}" for n in "ACGT"]].sum(axis=1)
        assert s.between(0.0, 1.0 + 1e-12).all(), f"{w}: base fractions must sum to <= 1"
        assert (s > 0.99).mean() > 0.95, f"{w}: nearly every window should be pure ACGT"
    print(f"  OK  {X.shape} pos_ features | no NaN | every window composition in [0, 1] and sums to <= 1")


@needs_train
def test_motif_features_on_train():
    seqs = train_sequences()
    X = motif_features(seqs)
    assert X.shape == (len(seqs), len(MOTIF_COLS)) and X.index.equals(seqs.index)
    assert not X.isna().any().any()
    lengths = load_raw_train()["length"].to_numpy()
    assert (X["motif_polyc_max"].to_numpy() <= lengths).all()
    assert (X["motif_ppt_max"] >= X["motif_polyc_max"]).all(), "a C tract is a pyrimidine tract"
    assert X["motif_pyr_frac"].between(0, 1).all()
    assert X["motif_has_yn_xm_aug"].isin([0.0, 1.0]).all()
    hits = X["motif_has_yn_xm_aug"].mean()
    assert 0.0 < hits < 1.0, f"Yn-Xm-AUG must discriminate, not fire on every row (got {hits:.0%})"
    print(f"  OK  {X.shape} motif_ features | no NaN | Yn-Xm-AUG on {hits:.0%} of rows | "
          f"median poly-C {X['motif_polyc_max'].median():.0f} nt, median PPT {X['motif_ppt_max'].median():.0f} nt")


@needs_train
def test_build_features_on_train():
    seqs = train_sequences().iloc[:50]
    X = build_features(seqs, ks=(1, 2, 3))
    assert X.index.equals(seqs.index)
    assert X.columns.is_unique and not X.isna().any().any()
    prefixes = {"length", "gc"} | {c.split("_")[0] for c in X.columns}
    assert {"k1", "k2", "k3", "pos", "motif"} <= prefixes
    print(f"  OK  build_features {X.shape} on real sequences | guid index | unique columns")


@needs_train
@needs_rna
def test_structure_features_match_direct_rnafold():
    train = load_raw_train()
    S = structure_features(train_sequences().iloc[:6], n_jobs=1)
    check_structure(S, train, n_direct=6)
    print(S.iloc[:3, :6].round(3).to_string())


@needs_train
@needs_rna
def test_structure_profile_on_train():
    seqs = train_sequences().iloc[:6]
    X = structure_profile_features(seqs, n_jobs=1)
    assert list(X.columns) == structure_profile_names()
    assert X.index.equals(seqs.index) and not X.isna().any().any()
    assert X.filter(like="_paired").to_numpy().min() >= 0.0
    assert X.filter(like="_paired").to_numpy().max() <= 1.0
    assert (X["struct_mfe_per_nt"] < 0).all()
    assert (X["struct_n_hairpins"] > 0).all()
    print(f"  OK  {X.shape} struct_ features | paired fractions in [0, 1] | "
          f"{X['struct_n_hairpins'].mean():.1f} hairpins per sequence on average")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    skipped = 0
    for fn in tests:
        reasons = [m.kwargs.get("reason") for m in getattr(fn, "pytestmark", [])
                   if m.name == "skipif" and m.args and m.args[0]]
        if reasons:
            print(f"{fn.__name__} ... SKIPPED ({reasons[0]})")
            skipped += 1
            continue
        print(f"{fn.__name__} ...")
        fn()
    print(f"\n{len(tests) - skipped} tests passed, {skipped} skipped")
