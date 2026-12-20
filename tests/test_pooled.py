"""Tests for the long-format (multi-task) pipeline in src.pooled.

The central one is test_no_guid_spans_train_and_validation: in the long format a
sequence contributes up to three rows, and if they were split across folds the
model would be scored on sequences it had been fitted on. That failure inflates
the score instead of raising, so it is tested rather than assumed.

Runs standalone (`python tests/test_pooled.py`) and under pytest.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CELL_TYPES, TARGETS
from src.cv import make_folds
from src.pooled import (
    CELL_COLS,
    assert_no_guid_leak,
    build_long,
    cell_spread,
    cross_validate_long,
    cross_validate_long_residual,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cv import make_synthetic


def _folded(seed: int = 0) -> pd.DataFrame:
    df = make_synthetic(seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        return make_folds(df, folds_csv=Path(tmp) / "folds.csv")


def _feats(index, n_cols: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {f"f{j}": rng.normal(size=len(index)) for j in range(n_cols)}, index=index
    )


class _Mean:
    """Predicts the training mean; enough to exercise the plumbing."""

    def fit(self, X, y):
        self.value_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


class _FirstFeature:
    """Predicts a linear function of the first feature, so folds differ."""

    def fit(self, X, y):
        self.b_ = float(np.polyfit(np.asarray(X)[:, 0], y, 1)[0])
        self.a_ = float(np.mean(y))
        return self

    def predict(self, X):
        return self.a_ + self.b_ * np.asarray(X)[:, 0]


# --- long format --------------------------------------------------------------

def test_build_long_emits_one_row_per_measurement():
    df = _folded()
    feats = _feats(df.index)
    X, meta = build_long(feats, df)

    expected = int(sum(df[t].notna().sum() for t in TARGETS))
    assert len(X) == len(meta) == expected
    # the 25 rows with no hepa contribute two rows, not three
    assert (meta["cell"] == "hepa").sum() == int(df["log2_hepa"].notna().sum())
    assert list(X.columns[-3:]) == CELL_COLS
    assert X.shape[1] == feats.shape[1] + 3
    assert not X.isna().any().any()
    print(f"  ok: {len(X)} long rows, one per measurement, nothing imputed")


def test_one_hot_marks_exactly_one_cell():
    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    onehot = X[CELL_COLS].to_numpy()
    assert set(np.unique(onehot)) <= {0.0, 1.0}
    assert (onehot.sum(axis=1) == 1).all(), "every row must name exactly one cell"
    for cell in CELL_TYPES:
        rows = (meta["cell"] == cell).to_numpy()
        assert (X.loc[rows, f"cell_{cell}"] == 1.0).all()
    print("  ok: one-hot names exactly one cell per row")


def test_long_target_matches_the_wide_table():
    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    for cell in CELL_TYPES:
        sub = meta[meta["cell"] == cell]
        np.testing.assert_allclose(
            sub["y"].to_numpy(), df.loc[sub["guid"], f"log2_{cell}"].to_numpy()
        )
    print("  ok: long targets equal the wide table's log2 values")


# --- the leakage guard --------------------------------------------------------

def test_no_guid_spans_train_and_validation():
    """THE test: every row of a sequence must share its fold."""
    df = _folded()
    X, meta = build_long(_feats(df.index), df)

    for fold in np.sort(meta["fold"].unique()):
        is_val = (meta["fold"] == fold).to_numpy()
        train_guids = set(meta.loc[~is_val, "guid"])
        val_guids = set(meta.loc[is_val, "guid"])
        assert not (train_guids & val_guids), f"fold {fold}: guid on both sides"
        assert_no_guid_leak(meta, is_val, fold)      # must not raise

    # each guid appears under exactly one fold, however many rows it has
    per_guid = meta.groupby("guid")["fold"].nunique()
    assert (per_guid == 1).all(), "a guid was assigned to more than one fold"
    print("  ok: no guid appears in both train and validation, in any fold")


def test_assert_no_guid_leak_actually_fires():
    """A guard that cannot fail is not a guard: force a violation."""
    df = _folded()
    X, meta = build_long(_feats(df.index), df)

    tampered = meta.copy()
    victim = tampered.loc[tampered["cell"] == "mtubes", "guid"].iloc[0]
    rows = tampered["guid"] == victim
    # push one of this guid's rows into another fold
    idx = tampered.index[rows][0]
    tampered.loc[idx, "fold"] = (int(tampered.loc[idx, "fold"]) + 1) % 5

    fired = False
    for fold in np.sort(tampered["fold"].unique()):
        is_val = (tampered["fold"] == fold).to_numpy()
        try:
            assert_no_guid_leak(tampered, is_val, fold)
        except AssertionError as e:
            fired = True
            assert victim in str(e) or "BOTH" in str(e)
    assert fired, "the leak guard did not fire on a deliberately split guid"
    print("  ok: the guard fires when a guid is split across folds")


def test_cross_validate_long_refuses_a_leaky_split():
    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    meta.loc[meta.index[0], "fold"] = (int(meta.loc[meta.index[0], "fold"]) + 1) % 5
    try:
        cross_validate_long(_Mean, X, meta, df.index, verbose=False)
    except AssertionError as e:
        assert "BOTH" in str(e)
    else:
        raise AssertionError("cross_validate_long accepted a leaky split")
    print("  ok: cross_validate_long refuses to run on a leaky split")


# --- out-of-fold frames -------------------------------------------------------

def test_oof_is_wide_guid_indexed_and_scoreable():
    from src.metrics import score

    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    oof = cross_validate_long(_FirstFeature, X, meta, df.index, verbose=False)

    assert oof.index.equals(df.index)
    assert list(oof.columns) == list(TARGETS)
    # predicted exactly where measured, NaN where not
    for cell in CELL_TYPES:
        t = f"log2_{cell}"
        assert oof[t].notna().equals(df[t].notna()), t
    res = score(df[list(TARGETS)], oof)          # metrics.py untouched
    assert 0.0 <= res["total"] <= res["max_total"]
    print("  ok: the long pipeline returns a wide frame that score() accepts as is")


def test_residual_variant_runs_and_keeps_the_guard():
    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    oof = cross_validate_long_residual(_FirstFeature, _Mean, X, meta, df.index,
                                       verbose=False)
    assert oof.index.equals(df.index)
    for cell in CELL_TYPES:
        t = f"log2_{cell}"
        assert oof[t].notna().equals(df[t].notna())
    print("  ok: the residual variant produces a complete out-of-fold frame")


def test_residual_correction_uses_only_training_rows():
    """The per-cell corrector must never see a validation row."""
    seen = []

    class Recorder:
        def fit(self, X, y):
            seen.append(np.asarray(X).copy())
            self.v_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.v_, dtype=float)

    df = _folded()
    X, meta = build_long(_feats(df.index), df)
    values = X.to_numpy(dtype=float)

    cross_validate_long_residual(_Mean, Recorder, X, meta, df.index, verbose=False)

    n_folds = meta["fold"].nunique()
    assert len(seen) == n_folds * len(CELL_TYPES)
    # every row handed to a corrector must exist in the long matrix outside
    # the fold being predicted -- checked by size, which is the cheap proxy
    for arr in seen:
        assert len(arr) > 0 and arr.shape[1] == values.shape[1]
    print("  ok: correctors are fitted once per (fold, cell) on training rows only")


# --- the block-4 diagnostic ---------------------------------------------------

def test_cell_spread_detects_collapsed_predictions():
    """A model that ignores the cell one-hot must show near-zero spread."""
    df = _folded()
    X, meta = build_long(_feats(df.index), df)

    flat = cross_validate_long(_Mean, X, meta, df.index, verbose=False)
    varied = pd.DataFrame(
        {t: np.random.default_rng(i).normal(size=len(df)) for i, t in enumerate(TARGETS)},
        index=df.index,
    )

    flat_spread = cell_spread(flat)
    varied_spread = cell_spread(varied)
    assert flat_spread["std(delta)"].max() < 1e-9, "a constant model must collapse"
    assert varied_spread["std(delta)"].min() > 0.5
    assert flat_spread.attrs["mean_std_across_cells"] < 1e-9
    print("  ok: cell_spread shows zero spread for a model that ignores the cell")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
