"""Long-format (multi-task) pipeline: one model for all three cell types.

Three separate models never see that mtubes and tcell measure related things
(their log2 activities correlate at 0.744) and that mtubes has only 207 actives
to learn from. In the long format a row is a (sequence, cell type) pair, the
cell type is just another feature, and a single model is fitted on every
measurement at once -- 4970 rows instead of three times ~1650.

Why this needs its own cross-validation loop: src.cv.cross_validate indexes
every table by guid and REJECTS duplicated guids, which is correct for the wide
format and impossible to satisfy here, where each guid appears once per cell
type. Rather than weaken that guard, the long format gets its own loop.

The leakage risk is the whole ball game. Each sequence contributes up to three
rows, and if any of them lands in a different fold than the others the model has
seen the sequence while being scored on it, and the result is fake. Folds are
assigned per guid in the wide table and then mapped onto the long rows, so the
property holds by construction -- and is asserted on every fold anyway, because
a silent violation here would look like a breakthrough.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CELL_TYPES, TARGETS

#: one-hot columns identifying the cell type of a long-format row
CELL_COLS = [f"cell_{c}" for c in CELL_TYPES]


def build_long(features_df: pd.DataFrame, df: pd.DataFrame,
               targets=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide (guid x features) -> long ((guid, cell) x features + one-hot cell).

    Only measured rows are emitted: a sequence with no hepa reading contributes
    two rows, not three. Nothing is imputed.

    Returns (X_long, meta) where meta carries guid, cell, y and fold, aligned
    positionally with X_long.
    """
    targets = list(targets) if targets is not None else list(TARGETS)
    # `fold` is required for cross-validation and absent when fitting the final
    # model on everything, so it is carried through when present and simply left
    # out otherwise. cross_validate_long still demands it.
    has_fold = "fold" in df.columns
    if not features_df.index.equals(df.index):
        features_df = features_df.reindex(df.index)
        if features_df.isna().any().any():
            raise ValueError("features_df does not cover every guid in df")

    x_parts, meta_parts = [], []
    for target in targets:
        cell = target.replace("log2_", "")
        measured = df[target].notna().to_numpy()
        if not measured.any():
            continue

        block = features_df.loc[measured].reset_index(drop=True)
        for other in CELL_TYPES:                      # one-hot, fixed column order
            block[f"cell_{other}"] = 1.0 if other == cell else 0.0

        part = pd.DataFrame({
            "guid": df.index[measured],
            "cell": cell,
            "y": df.loc[measured, target].to_numpy(dtype=float),
        })
        if has_fold:
            part["fold"] = df.loc[measured, "fold"].to_numpy(dtype=int)
        meta_parts.append(part)
        x_parts.append(block)

    X_long = pd.concat(x_parts, ignore_index=True)
    meta = pd.concat(meta_parts, ignore_index=True)

    if len(X_long) != len(meta):
        raise RuntimeError(f"long format out of step: {len(X_long)} vs {len(meta)}")
    if X_long.isna().any().any():
        raise ValueError("long feature matrix contains NaN")
    return X_long, meta


def assert_no_guid_leak(meta: pd.DataFrame, is_val: np.ndarray, fold) -> None:
    """Fail if any guid has rows on both sides of the split.

    This is THE check for the long format. Grouping folds by cluster already
    keeps a sequence whole, but a mistake here inflates the score instead of
    raising, so it is verified rather than trusted.
    """
    train_guids = pd.Index(meta.loc[~is_val, "guid"]).unique()
    val_guids = pd.Index(meta.loc[is_val, "guid"]).unique()
    both = train_guids.intersection(val_guids)
    if len(both):
        raise AssertionError(
            f"fold {fold}: {len(both)} guid(s) appear in BOTH train and validation, "
            f"e.g. {list(both[:5])}. Every row of a sequence must share its fold, "
            "otherwise the model is scored on sequences it was fitted on."
        )


def _empty_oof(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=list(TARGETS), dtype=float)


def _scatter(oof: pd.DataFrame, sub: pd.DataFrame, pred: np.ndarray) -> None:
    """Write long predictions back into the wide frame, by guid and cell."""
    for cell in CELL_TYPES:
        m = (sub["cell"] == cell).to_numpy()
        if m.any():
            oof.loc[sub.loc[m, "guid"], f"log2_{cell}"] = pred[m]


def cross_validate_long(model_factory, X_long: pd.DataFrame, meta: pd.DataFrame,
                        index: pd.Index, verbose: bool = True) -> pd.DataFrame:
    """Out-of-fold predictions from ONE model fitted on all cell types at once.

    Returns a wide guid-indexed frame with the three target columns, exactly the
    shape src.metrics.score expects, so scoring needs no change at all.
    """
    oof = _empty_oof(index)
    values = X_long.to_numpy(dtype=float)
    y = meta["y"].to_numpy(dtype=float)

    for fold in np.sort(meta["fold"].unique()):
        is_val = (meta["fold"] == fold).to_numpy()
        assert_no_guid_leak(meta, is_val, fold)

        model = model_factory()
        model.fit(values[~is_val], y[~is_val])
        pred = np.asarray(model.predict(values[is_val]), dtype=float)
        _scatter(oof, meta.loc[is_val], pred)

        if verbose:
            print(f"  fold {fold}: train {int((~is_val).sum())} long rows, "
                  f"val {int(is_val.sum())}")
    return oof


def cross_validate_long_residual(base_factory, residual_factory,
                                 X_long: pd.DataFrame, meta: pd.DataFrame,
                                 index: pd.Index, verbose: bool = True) -> pd.DataFrame:
    """Pooled model, then a per-cell model fitted on ITS RESIDUALS.

    Shared structure is learned once on all 4970 rows; whatever the shared model
    systematically misses for one cell type is then learned by a small model
    trained only on that cell type's rows.

    The residuals are taken on the TRAINING part of the fold only, and the
    per-cell models never see a validation row. They are in-sample residuals of
    the base model, which is the honest limitation of the cheap version: the
    base model has already partly fitted them, so they understate what the
    correction would face on fresh data. Removing that bias needs an inner
    cross-validation inside each training fold (5x the fitting), which buys
    accuracy of the diagnosis, not of the model. The direction of the bias is
    known -- it flatters the correction -- so a correction that fails to help
    here would not have helped with the costlier version either.
    """
    oof = _empty_oof(index)
    values = X_long.to_numpy(dtype=float)
    y = meta["y"].to_numpy(dtype=float)

    for fold in np.sort(meta["fold"].unique()):
        is_val = (meta["fold"] == fold).to_numpy()
        assert_no_guid_leak(meta, is_val, fold)
        is_train = ~is_val

        base = base_factory()
        base.fit(values[is_train], y[is_train])
        pred = np.asarray(base.predict(values[is_val]), dtype=float)

        # residuals on the TRAINING rows only
        residual = np.full(len(y), np.nan)
        residual[is_train] = y[is_train] - base.predict(values[is_train])

        cells = meta["cell"].to_numpy()
        sub = meta.loc[is_val]
        val_cells = cells[is_val]
        for cell in CELL_TYPES:
            train_c = is_train & (cells == cell)
            val_c = val_cells == cell
            if train_c.sum() == 0 or not val_c.any():
                continue
            corrector = residual_factory()
            corrector.fit(values[train_c], residual[train_c])
            pred[val_c] += np.asarray(
                corrector.predict(values[is_val][val_c]), dtype=float
            )

        _scatter(oof, sub, pred)
        if verbose:
            print(f"  fold {fold}: base on {int(is_train.sum())} rows, "
                  f"3 per-cell correctors")
    return oof


def cell_spread(pred: pd.DataFrame, pairs=None) -> pd.DataFrame:
    """How far apart the three cell-type predictions are for the same sequence.

    Block 4 is scored on the pairwise differences y_c - y_c'. In the long format
    the only thing distinguishing a sequence's three rows is the one-hot cell
    column, so a model that rarely splits on it will return three near-identical
    numbers, the differences will collapse into noise and block 4 will fall
    apart. This measures that collapse directly instead of guessing at it.
    """
    from src.metrics import PAIRS

    pairs = pairs if pairs is not None else PAIRS
    rows = []
    for c0, c1 in pairs:
        delta = pred[f"log2_{c0}"] - pred[f"log2_{c1}"]
        rows.append({
            "pair": f"{c0}-{c1}",
            "n": int(delta.notna().sum()),
            "std(delta)": float(delta.std()),
            "mean|delta|": float(delta.abs().mean()),
        })
    frame = pd.DataFrame(rows)

    per_row = pred[list(TARGETS)].std(axis=1)
    frame.attrs["mean_std_across_cells"] = float(per_row.mean())
    return frame
