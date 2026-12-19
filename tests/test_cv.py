"""Tests for src.cv fold construction and out-of-fold prediction.

Team convention: every table is indexed by `guid`, row order is not meaningful.

Runs standalone (`python tests/test_cv.py`) so it needs no pytest; it is also a
valid pytest module.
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
    load_train,
    make_folds,
    MedianBaseline,
)
from src.config import ID_COL, CV_GROUP_COL, RANDOM_STATE


def make_synthetic(n_rows: int = 300, n_clusters: int = 80, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame INDEXED BY GUID, with multi-row clusters and missing hepa."""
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
    }).set_index(ID_COL)
    # mirror the real data: some rows have no hepa measurement at all
    df.loc[df.index[:25], "log2_hepa"] = np.nan
    df.loc[df.index[:25], "active_hepa"] = np.nan
    return df


def _folded(seed: int = 0) -> pd.DataFrame:
    df = make_synthetic(seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        return make_folds(df, folds_csv=Path(tmp) / "folds.csv")


def _feats(index, n_cols: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {f"f{j}": rng.normal(size=len(index)) for j in range(n_cols)}, index=index
    )


class _RecordingBaseline:
    """MedianBaseline that records how many rows each fit() saw."""

    seen: list = []

    def fit(self, X, y):
        type(self).seen.append(len(y))
        self.value_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


# --------------------------------------------------------------- fold structure

def test_folds_are_guid_indexed():
    out = _folded()
    assert out.index.name == ID_COL, out.index.name
    assert out.index.is_unique
    assert ID_COL not in out.columns, "guid should be the index, not also a column"
    assert "fold" in out.columns
    print(f"  ok: make_folds returns a guid-indexed frame, {len(out)} unique guids")


def test_no_cluster_spans_two_folds():
    out = _folded()
    per_cluster = out.groupby(CV_GROUP_COL)["fold"].nunique()
    offenders = per_cluster[per_cluster > 1]
    assert offenders.empty, f"clusters split across folds: {offenders.to_dict()}"
    assert out["fold"].nunique() == N_SPLITS
    assert out["fold"].between(0, N_SPLITS - 1).all()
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


def test_folds_csv_is_mapped_by_guid_not_position():
    """Rows reordered on disk or in memory must keep their fold."""
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "folds.csv"
        first = make_folds(df, folds_csv=path)
        assert path.exists()

        stored = pd.read_csv(path)
        assert list(stored.columns) == [ID_COL, CV_GROUP_COL, "fold"], stored.columns

        # shuffle the rows: a positional read would scramble the assignment
        shuffled = df.sample(frac=1.0, random_state=123)
        second = make_folds(shuffled, folds_csv=path)

    joined = first[["fold"]].join(second[["fold"]], suffixes=("_1", "_2"))
    assert (joined["fold_1"] == joined["fold_2"]).all(), "folds were not mapped by guid"
    assert not second.index.equals(first.index), "test should actually reorder rows"
    print(f"  ok: folds.csv mapped by guid; {len(joined)} guids keep their fold "
          "after shuffling")


def test_load_train_rejects_duplicate_guids():
    import io as _io
    good = "guid\tlog2_mtubes\ng1\t1.0\ng2\t2.0\n"
    dup = "guid\tlog2_mtubes\ng1\t1.0\ng1\t2.0\n"
    with tempfile.TemporaryDirectory() as tmp:
        p_good, p_dup = Path(tmp) / "good.tsv", Path(tmp) / "dup.tsv"
        p_good.write_text(good, encoding="utf-8")
        p_dup.write_text(dup, encoding="utf-8")

        ok = load_train(p_good)
        assert ok.index.name == ID_COL and list(ok.index) == ["g1", "g2"]
        try:
            load_train(p_dup)
        except ValueError as exc:
            assert "duplicat" in str(exc).lower(), str(exc)
            print("  ok: load_train indexes by guid and rejects duplicates")
            return
    raise AssertionError("load_train accepted duplicated guids")


# --------------------------------------------------------------- alignment

def test_shuffled_feature_order_gives_identical_result():
    """(a) Reordered features must be realigned by guid, not rejected or misused."""
    out = _folded()
    feats = _feats(out.index)
    shuffled = feats.sample(frac=1.0, random_state=99)
    assert not shuffled.index.equals(feats.index), "test should actually reorder"

    oof_a = cross_validate(MedianBaseline, feats, out, verbose=False)
    oof_b = cross_validate(MedianBaseline, shuffled, out, verbose=False)

    pd.testing.assert_frame_equal(oof_a, oof_b)
    print(f"  ok: shuffled features give a bit-identical OOF frame ({len(oof_a)} rows)")


def test_shuffled_df_order_gives_same_values_per_guid():
    """Reordering df itself must not change any guid's prediction."""
    out = _folded()
    feats = _feats(out.index)
    oof_a = cross_validate(MedianBaseline, feats, out, verbose=False)

    out_sh = out.sample(frac=1.0, random_state=7)
    oof_b = cross_validate(MedianBaseline, feats, out_sh, verbose=False)

    pd.testing.assert_frame_equal(oof_a, oof_b.reindex(oof_a.index))
    print("  ok: reordering df leaves every guid's prediction unchanged")


def test_different_guid_sets_rejected():
    """(b) A different SET of guids is an error naming the count and examples."""
    out = _folded()
    feats = _feats(out.index)

    dropped = feats.iloc[:-3]
    try:
        cross_validate(MedianBaseline, dropped, out, verbose=False)
    except ValueError as exc:
        msg = str(exc)
        assert "guid" in msg.lower(), msg
        assert "3" in msg, msg
        assert "g00297" in msg or "g0029" in msg, msg
    else:
        raise AssertionError("missing guids passed unnoticed")

    renamed = feats.copy()
    renamed.index = [f"x{i:05d}" for i in range(len(renamed))]
    try:
        cross_validate(MedianBaseline, renamed, out, verbose=False)
    except ValueError as exc:
        assert "guid" in str(exc).lower()
        print("  ok: missing and foreign guids both rejected, with counts and examples")
        return
    raise AssertionError("a completely different guid set passed unnoticed")


def test_oof_is_guid_indexed():
    """(c) Out-of-fold predictions come back indexed by guid."""
    out = _folded()
    feats = _feats(out.index)
    oof = cross_validate(MedianBaseline, feats, out, verbose=False)

    assert oof.index.name == ID_COL, oof.index.name
    assert oof.index.equals(out.index)
    assert oof.index.is_unique
    print(f"  ok: OOF frame is indexed by guid ({oof.index.name}), {len(oof)} rows")


# --------------------------------------------------------------- masking / guards

def test_nan_targets_stay_nan_in_oof():
    out = _folded()
    feats = _feats(out.index)
    oof = cross_validate(MedianBaseline, feats, out, verbose=False)

    nan_rows = out["log2_hepa"].isna()
    assert oof.loc[nan_rows, "log2_hepa"].isna().all(), "NaN targets were imputed"
    assert oof.loc[~nan_rows, "log2_hepa"].notna().all(), "measured rows left unpredicted"
    assert oof["log2_mtubes"].notna().all()
    print(f"  ok: {int(nan_rows.sum())} NaN-hepa rows stayed NaN out-of-fold")


def test_row_mask_shrinks_train_but_not_test():
    out = _folded()
    feats = _feats(out.index)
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

    assert n_train_masked < n_train_plain, (n_train_masked, n_train_plain)
    assert oof_masked[target].notna().sum() == oof_plain[target].notna().sum()
    assert oof_masked[target].notna().all()
    print(f"  ok: train rows {n_train_plain} -> {n_train_masked} with row_mask; "
          f"test coverage unchanged at {int(oof_masked[target].notna().sum())}")


def test_row_mask_series_is_aligned_by_guid():
    """A reordered mask Series must be realigned, a foreign one rejected."""
    out = _folded()
    feats = _feats(out.index)
    target = "log2_mtubes"
    mask = pd.Series((out[target] > 0).to_numpy(), index=out.index)

    a = cross_validate(MedianBaseline, feats, out, targets=[target],
                       row_mask={target: mask}, verbose=False)
    b = cross_validate(MedianBaseline, feats, out, targets=[target],
                       row_mask={target: mask.sample(frac=1.0, random_state=5)},
                       verbose=False)
    pd.testing.assert_frame_equal(a, b)

    foreign = mask.copy()
    foreign.index = [f"z{i:05d}" for i in range(len(foreign))]
    try:
        cross_validate(MedianBaseline, feats, out, targets=[target],
                       row_mask={target: foreign}, verbose=False)
    except ValueError as exc:
        assert "guid" in str(exc).lower()
        print("  ok: row_mask Series realigned by guid; foreign guids rejected")
        return
    raise AssertionError("row_mask with foreign guids passed unnoticed")


def test_row_mask_rejects_bad_shape_and_dtype():
    out = _folded()
    feats = _feats(out.index)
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
    print("  ok: bad shape, dtype, unknown target and non-dict all rejected")


def test_leaky_columns_rejected():
    out = _folded()
    feats = _feats(out.index)
    feats["log2_mtubes"] = out["log2_mtubes"]
    try:
        cross_validate(MedianBaseline, feats, out, verbose=False)
    except ValueError as exc:
        assert "log2_mtubes" in str(exc)
        print("  ok: leaky feature column rejected")
        return
    raise AssertionError("a target column passed through as a feature")


def test_nan_and_inf_features_rejected():
    n = 50
    idx = pd.Index([f"g{i:05d}" for i in range(n)], name=ID_COL)
    ok = pd.DataFrame({"a": np.ones(n), "b": np.arange(n, dtype=float)}, index=idx)
    check_feature_frame(ok)   # must not raise

    with_nan = ok.copy()
    with_nan.loc["g00003", "a"] = np.nan
    try:
        check_feature_frame(with_nan)
        raise AssertionError("NaN feature accepted")
    except ValueError as exc:
        assert "NaN" in str(exc) and "'a'" in str(exc).replace('"', "'"), str(exc)

    with_inf = ok.copy()
    with_inf.loc["g00005", "b"] = np.inf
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


# --- sample weights -----------------------------------------------------------

def _weight_recorder():
    """An estimator that remembers the weights it was fitted with."""
    seen = []

    class Recorder:
        def fit(self, X, y, sample_weight=None):
            seen.append(None if sample_weight is None else np.asarray(sample_weight).copy())
            self.value_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.value_, dtype=float)

    return Recorder, seen


def test_sample_weight_reaches_only_the_training_slice():
    """Each fold's weight vector must be the training rows' weights, never the fold's."""
    out = _folded()
    feats = _feats(out.index)
    target = "log2_mtubes"

    w = pd.Series(np.arange(len(out), dtype=float) + 1.0, index=out.index)
    Recorder, seen = _weight_recorder()
    cross_validate(Recorder, feats, out, targets=[target],
                   sample_weight={target: w}, verbose=False)

    n_folds = out["fold"].nunique()
    assert len(seen) == n_folds
    for k, got in zip(np.sort(out["fold"].unique()), seen):
        expected = w[(out["fold"] != k) & out[target].notna()].to_numpy()
        assert got is not None
        assert len(got) == len(expected)
        np.testing.assert_allclose(np.sort(got), np.sort(expected))
        # the held-out fold's weights are nowhere in what fit() saw
        held_out = set(w[out["fold"] == k].to_numpy())
        assert not (set(got) & held_out - set(expected))


def test_sample_weight_is_aligned_by_guid_not_position():
    out = _folded()
    feats = _feats(out.index)
    target = "log2_mtubes"
    w = pd.Series(np.arange(len(out), dtype=float) + 1.0, index=out.index)

    Recorder, seen_a = _weight_recorder()
    cross_validate(Recorder, feats, out, targets=[target],
                   sample_weight={target: w}, verbose=False)
    Recorder2, seen_b = _weight_recorder()
    cross_validate(Recorder2, feats, out, targets=[target],
                   sample_weight={target: w.sample(frac=1.0, random_state=0)},
                   verbose=False)

    for a, b in zip(seen_a, seen_b):
        np.testing.assert_allclose(a, b)


def test_no_sample_weight_fits_exactly_as_before():
    """The default path must be untouched: fit() sees sample_weight=None."""
    out = _folded()
    feats = _feats(out.index)
    Recorder, seen = _weight_recorder()
    cross_validate(Recorder, feats, out, targets=["log2_mtubes"], verbose=False)
    assert seen and all(s is None for s in seen)


def test_bad_sample_weight_is_rejected():
    out = _folded()
    feats = _feats(out.index)
    target = "log2_mtubes"
    good = np.ones(len(out))

    for bad, needle in [
        (np.ones(len(out) - 1), "shape"),
        (np.where(np.arange(len(out)) == 0, np.nan, 1.0), "non-finite"),
        (np.where(np.arange(len(out)) == 0, -1.0, 1.0), "negative"),
    ]:
        try:
            cross_validate(MedianBaseline, feats, out, targets=[target],
                           sample_weight={target: bad}, verbose=False)
        except ValueError as e:
            assert needle in str(e), f"{needle!r} not in {e}"
        else:
            raise AssertionError(f"{needle}: no error raised")

    try:
        cross_validate(MedianBaseline, feats, out, targets=[target],
                       sample_weight={"log2_nonexistent": good}, verbose=False)
    except ValueError as e:
        assert "not being fitted" in str(e)
    else:
        raise AssertionError("unknown target: no error raised")

    try:
        cross_validate(MedianBaseline, feats, out, targets=[target],
                       sample_weight=good, verbose=False)
    except ValueError as e:
        assert "must be a dict" in str(e)
    else:
        raise AssertionError("non-dict: no error raised")


def test_estimator_without_sample_weight_gives_a_clear_error():
    out = _folded()
    feats = _feats(out.index)
    target = "log2_mtubes"

    class NoWeights:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    try:
        cross_validate(NoWeights, feats, out, targets=[target],
                       sample_weight={target: np.ones(len(out))}, verbose=False)
    except TypeError as e:
        assert "does not accept sample_weight" in str(e)
    else:
        raise AssertionError("no TypeError raised")
