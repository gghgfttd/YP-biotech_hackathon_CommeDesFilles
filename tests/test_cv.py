"""Tests for src.cv fold construction.

Runs standalone (`python tests/test_cv.py`) so it needs no pytest; it is also a
valid pytest module if pytest is installed later.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv import (
    N_SPLITS,
    check_feature_frame,
    cross_validate,
    make_folds,
    MedianBaseline,
)
from src.config import ID_COL, CV_GROUP_COL, RANDOM_STATE


def make_synthetic(n_rows: int = 300, n_clusters: int = 80, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame with the columns make_folds needs, including multi-row clusters."""
    rng = np.random.default_rng(seed)
    cluster = rng.integers(0, n_clusters, size=n_rows)
    df = pd.DataFrame({
        ID_COL: [f"g{i:05d}" for i in range(n_rows)],
        CV_GROUP_COL: cluster,
        # cluster-correlated label, so stratification and grouping genuinely conflict
        "active_mtubes": ((cluster % 7) == 0).astype(int),
        "active_tcell": rng.integers(0, 2, size=n_rows),
        "active_hepa": rng.integers(0, 2, size=n_rows).astype(float),
        "log2_mtubes": rng.normal(size=n_rows),
        "log2_tcell": rng.normal(size=n_rows),
        "log2_hepa": rng.normal(size=n_rows),
    })
    # mirror the real data: some rows have no hepa measurement at all
    df.loc[df.index[:25], "log2_hepa"] = np.nan
    df.loc[df.index[:25], "active_hepa"] = np.nan
    return df


def test_no_cluster_spans_two_folds():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        out = make_folds(df, folds_csv=Path(tmp) / "folds.csv")

    per_cluster = out.groupby(CV_GROUP_COL)["fold"].nunique()
    offenders = per_cluster[per_cluster > 1]
    assert offenders.empty, f"clusters split across folds: {offenders.to_dict()}"
    assert out["fold"].nunique() == N_SPLITS
    assert out["fold"].between(0, N_SPLITS - 1).all()
    assert len(out) == len(df)
    print(f"  ok: {per_cluster.size} clusters, none spanning folds; "
          f"{N_SPLITS} folds sized {sorted(out['fold'].value_counts().tolist())}")


def test_deterministic_for_same_seed():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        a = make_folds(df, folds_csv=Path(tmp) / "a.csv")
    with tempfile.TemporaryDirectory() as tmp:
        b = make_folds(df, folds_csv=Path(tmp) / "b.csv")

    assert a["fold"].equals(b["fold"]), "same seed produced different folds"
    print(f"  ok: two independent builds at random_state={RANDOM_STATE} agree on all "
          f"{len(a)} rows")


def test_folds_csv_is_reused_not_recomputed():
    """Second call must read the stored file rather than re-splitting."""
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "folds.csv"
        first = make_folds(df, folds_csv=path)
        assert path.exists()
        # shuffle the row order: a re-split would assign differently, a read must not
        shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
        second = make_folds(shuffled, folds_csv=path)

    merged = first[[ID_COL, "fold"]].merge(second[[ID_COL, "fold"]], on=ID_COL,
                                           suffixes=("_1", "_2"))
    assert (merged["fold_1"] == merged["fold_2"]).all(), "stored folds were not reused"
    print(f"  ok: folds.csv reused; {len(merged)} guids keep their fold under reordering")


def test_nan_targets_stay_nan_in_oof():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        out = make_folds(df, folds_csv=Path(tmp) / "folds.csv")

    feats = pd.DataFrame({"f0": np.arange(len(out), dtype=float),
                          "f1": np.ones(len(out))})
    oof = cross_validate(MedianBaseline, feats, out, verbose=False)

    nan_rows = out["log2_hepa"].isna()
    assert oof.loc[nan_rows, "log2_hepa"].isna().all(), "NaN targets were imputed"
    assert oof.loc[~nan_rows, "log2_hepa"].notna().all(), "measured rows left unpredicted"
    assert oof["log2_mtubes"].notna().all()
    print(f"  ok: {int(nan_rows.sum())} NaN-hepa rows stayed NaN out-of-fold")


def test_leaky_columns_rejected():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        out = make_folds(df, folds_csv=Path(tmp) / "folds.csv")
    feats = pd.DataFrame({"f0": np.ones(len(out)), "log2_mtubes": out["log2_mtubes"]})
    try:
        cross_validate(MedianBaseline, feats, out, verbose=False)
    except ValueError as exc:
        assert "log2_mtubes" in str(exc)
        print("  ok: leaky feature column rejected")
        return
    raise AssertionError("a target column passed through as a feature")


class _RecordingBaseline:
    """MedianBaseline that records how many rows each fit() saw."""

    seen: list = []

    def fit(self, X, y):
        type(self).seen.append(len(y))
        self.value_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


def _folded(seed: int = 0):
    df = make_synthetic(seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        return make_folds(df, folds_csv=Path(tmp) / "folds.csv")


def test_row_mask_shrinks_train_but_not_test():
    """A mask of 'actives only' must cut training rows and leave test coverage whole."""
    out = _folded()
    feats = pd.DataFrame({"f0": np.arange(len(out), dtype=float)})
    target = "log2_mtubes"
    actives = (out[target] > 0).to_numpy()

    _RecordingBaseline.seen = []
    oof_plain = cross_validate(_RecordingBaseline, feats, out, targets=[target],
                               verbose=False)
    n_train_plain = sum(_RecordingBaseline.seen)

    _RecordingBaseline.seen = []
    oof_masked = cross_validate(_RecordingBaseline, feats, out, targets=[target],
                                row_mask={target: actives}, verbose=False)
    n_train_masked = sum(_RecordingBaseline.seen)

    assert n_train_masked < n_train_plain, (
        f"row_mask did not shrink training set: {n_train_masked} vs {n_train_plain}"
    )
    # test side untouched: every measured row still receives a prediction
    assert oof_masked[target].notna().sum() == oof_plain[target].notna().sum()
    assert oof_masked[target].notna().all()
    print(f"  ok: train rows {n_train_plain} -> {n_train_masked} with row_mask; "
          f"test coverage unchanged at {int(oof_masked[target].notna().sum())}")


def test_row_mask_absent_target_is_unaffected():
    """A mask naming only one target must not change the others."""
    out = _folded()
    feats = pd.DataFrame({"f0": np.arange(len(out), dtype=float)})
    both = ["log2_mtubes", "log2_tcell"]
    actives = (out["log2_mtubes"] > 0).to_numpy()

    plain = cross_validate(MedianBaseline, feats, out, targets=both, verbose=False)
    masked = cross_validate(MedianBaseline, feats, out, targets=both,
                            row_mask={"log2_mtubes": actives}, verbose=False)

    assert masked["log2_tcell"].equals(plain["log2_tcell"]), "unmasked target changed"
    assert not masked["log2_mtubes"].equals(plain["log2_mtubes"]), "masked target unchanged"
    print("  ok: masking one target leaves the other bit-identical")


def test_row_mask_rejects_bad_shape_and_index():
    out = _folded()
    feats = pd.DataFrame({"f0": np.ones(len(out))})
    target = "log2_mtubes"

    for bad, why in [
        ({target: np.ones(len(out) - 3, dtype=bool)}, "wrong length"),
        ({target: np.ones(len(out), dtype=int)}, "not boolean"),
        ({"log2_nonexistent": np.ones(len(out), dtype=bool)}, "unknown target"),
        (np.ones(len(out), dtype=bool), "not a dict"),
    ]:
        try:
            cross_validate(MedianBaseline, feats, out, targets=[target],
                           row_mask=bad, verbose=False)
        except ValueError:
            continue
        raise AssertionError(f"row_mask accepted a mask that is {why}")

    shifted = pd.Series(np.ones(len(out), dtype=bool), index=out.index + 1000)
    try:
        cross_validate(MedianBaseline, feats, out, targets=[target],
                       row_mask={target: shifted}, verbose=False)
    except ValueError as exc:
        assert "index" in str(exc).lower()
        print("  ok: bad shape, dtype, unknown target and misaligned index all rejected")
        return
    raise AssertionError("row_mask accepted a Series with a mismatched index")


def test_mismatched_index_rejected():
    """Equal length but different index must raise, not silently misalign."""
    out = _folded()
    feats = pd.DataFrame({"f0": np.arange(len(out), dtype=float)})
    shifted = feats.copy()
    shifted.index = shifted.index + 1

    try:
        cross_validate(MedianBaseline, shifted, out, verbose=False)
    except ValueError as exc:
        msg = str(exc)
        assert "index" in msg.lower(), msg
        assert len(shifted) == len(out), "test should use equal lengths"
        print("  ok: equal-length frames with different indexes rejected")
        return
    raise AssertionError("misaligned index passed unnoticed")


def test_nan_and_inf_features_rejected():
    n = 50
    ok = pd.DataFrame({"a": np.ones(n), "b": np.arange(n, dtype=float)})
    check_feature_frame(ok)   # must not raise

    with_nan = ok.copy()
    with_nan.loc[3, "a"] = np.nan
    try:
        check_feature_frame(with_nan)
        raise AssertionError("NaN feature accepted")
    except ValueError as exc:
        assert "NaN" in str(exc) and "'a'" in str(exc).replace('"', "'"), str(exc)

    with_inf = ok.copy()
    with_inf.loc[5, "b"] = np.inf
    try:
        check_feature_frame(with_inf)
        raise AssertionError("inf feature accepted")
    except ValueError as exc:
        assert "infinite" in str(exc) and "'b'" in str(exc).replace('"', "'"), str(exc)

    print("  ok: NaN and inf rejected, offending column named in both messages")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(f"{fn.__name__} ...")
        fn()
    print(f"\nall {len(tests)} tests passed")
