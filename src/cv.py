"""Cross-validation for the IRES regression task.

Folds are grouped by `cluster` (no cluster may span folds) and stratified on
`active_mtubes`, the scarcest of the three activity labels. The assignment is
written once to data/processed/folds.csv and reused afterwards, so every
experiment in the repo is compared on exactly the same split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    ACTIVE_COLS,
    CV_GROUP_COL,
    DATA_DIR,
    ID_COL,
    META_COLS,
    RANDOM_STATE,
    REL_COLS,
    SEQ_COL,
    TARGETS,
)

N_SPLITS = 5
STRATIFY_COL = "active_mtubes"
PROCESSED_DIR = DATA_DIR / "processed"
FOLDS_CSV = PROCESSED_DIR / "folds.csv"

# never allowed into the feature matrix: the targets themselves, anything derived
# from them, the CV group and the analysis-only metadata.
LEAKY_COLS = set(TARGETS) | set(REL_COLS) | set(ACTIVE_COLS) | set(META_COLS) | {
    CV_GROUP_COL, "fold", "n_celltypes_active", "n_celltypes_measured", SEQ_COL, ID_COL,
}


def make_folds(df: pd.DataFrame, folds_csv: Path | None = None,
               force: bool = False) -> pd.DataFrame:
    """Attach a `fold` column to `df`.

    Writes data/processed/folds.csv the first time and reads it afterwards, so the
    split is stable across sessions. Pass force=True to recompute and overwrite.
    """
    folds_csv = Path(folds_csv) if folds_csv is not None else FOLDS_CSV
    out = df.copy()

    if folds_csv.exists() and not force:
        stored = pd.read_csv(folds_csv)
        missing = set(out[ID_COL]) - set(stored[ID_COL])
        if missing:
            raise ValueError(
                f"{folds_csv} is missing {len(missing)} guid(s) present in df; "
                "delete the file or call make_folds(..., force=True) to rebuild."
            )
        mapping = stored.set_index(ID_COL)["fold"]
        out["fold"] = out[ID_COL].map(mapping).astype(int)
        return out

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    fold = np.full(len(out), -1, dtype=int)
    for k, (_, test_idx) in enumerate(
        splitter.split(out, y=out[STRATIFY_COL], groups=out[CV_GROUP_COL])
    ):
        fold[test_idx] = k
    if (fold < 0).any():
        raise RuntimeError("some rows were never assigned to a fold")
    out["fold"] = fold

    folds_csv.parent.mkdir(parents=True, exist_ok=True)
    out[[ID_COL, CV_GROUP_COL, "fold"]].to_csv(folds_csv, index=False)
    print(f"wrote {folds_csv} ({len(out)} rows, {N_SPLITS} folds)")
    return out


def print_fold_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fold x number of actives per target, plus fold size."""
    if "fold" not in df.columns:
        raise ValueError("df has no `fold` column -- call make_folds(df) first")

    rows = []
    for k, g in df.groupby("fold"):
        row = {"fold": k, "n_rows": len(g), "n_clusters": g[CV_GROUP_COL].nunique()}
        for cell, acol, tcol in zip(
            [c.replace("active_", "") for c in ACTIVE_COLS], ACTIVE_COLS, TARGETS
        ):
            measured = df[tcol].notna() & (df["fold"] == k)
            row[f"n_act_{cell}"] = int(g[acol].fillna(0).sum())
            row[f"pct_act_{cell}"] = round(
                100.0 * g[acol].fillna(0).sum() / max(int(measured.sum()), 1), 1
            )
            row[f"n_measured_{cell}"] = int(measured.sum())
        rows.append(row)

    table = pd.DataFrame(rows).set_index("fold")
    total = {"n_rows": len(df), "n_clusters": df[CV_GROUP_COL].nunique()}
    for cell, acol, tcol in zip(
        [c.replace("active_", "") for c in ACTIVE_COLS], ACTIVE_COLS, TARGETS
    ):
        total[f"n_act_{cell}"] = int(df[acol].fillna(0).sum())
        total[f"n_measured_{cell}"] = int(df[tcol].notna().sum())
        total[f"pct_act_{cell}"] = round(
            100.0 * df[acol].fillna(0).sum() / max(int(df[tcol].notna().sum()), 1), 1
        )
    table.loc["ALL"] = pd.Series(total)

    print(f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
          f"random_state={RANDOM_STATE}), groups={CV_GROUP_COL}, stratify={STRATIFY_COL}")
    print(table.to_string())
    return table


def check_feature_frame(features_df: pd.DataFrame) -> None:
    """Fail loudly if a leaky column reached the feature matrix."""
    bad = sorted(set(features_df.columns) & LEAKY_COLS)
    if bad:
        raise ValueError(f"leaky columns in features_df: {bad}")
    non_numeric = [c for c in features_df.columns
                   if not pd.api.types.is_numeric_dtype(features_df[c])]
    if non_numeric:
        raise ValueError(f"non-numeric feature columns: {non_numeric}")


def cross_validate(model_factory, features_df: pd.DataFrame, df: pd.DataFrame,
                   targets=None, verbose: bool = True) -> pd.DataFrame:
    """Out-of-fold predictions for every row and every target.

    model_factory() must return a fresh unfitted estimator with .fit(X, y) and
    .predict(X); it is called once per (fold, target), so no state leaks between
    folds. Rows whose target is NaN are skipped for that target, both when
    fitting and when predicting -- the OOF value stays NaN.

    Returns a DataFrame indexed like `df`, with one column per target.
    """
    targets = list(targets) if targets is not None else list(TARGETS)
    if "fold" not in df.columns:
        raise ValueError("df has no `fold` column -- call make_folds(df) first")
    if len(features_df) != len(df):
        raise ValueError(f"features_df has {len(features_df)} rows, df has {len(df)}")
    check_feature_frame(features_df)

    X = features_df.to_numpy(dtype=float)
    oof = pd.DataFrame(np.nan, index=df.index, columns=targets, dtype=float)
    folds = np.sort(df["fold"].unique())

    for target in targets:
        y_all = df[target].to_numpy(dtype=float)
        has_y = np.isfinite(y_all)
        for k in folds:
            is_test = (df["fold"] == k).to_numpy()
            train_mask = (~is_test) & has_y      # NaN targets never used for fitting
            test_mask = is_test & has_y          # NaN targets never scored

            if train_mask.sum() == 0 or test_mask.sum() == 0:
                continue
            model = model_factory()
            model.fit(X[train_mask], y_all[train_mask])
            oof.loc[test_mask, target] = model.predict(X[test_mask])

        if verbose:
            n = int(oof[target].notna().sum())
            print(f"  {target:12} out-of-fold predictions: {n}/{len(df)} "
                  f"({int(has_y.sum())} measured)")
    return oof


# --- trivial baselines -------------------------------------------------------

class MedianBaseline:
    """Predicts the median of the training fold, ignoring the features."""

    def fit(self, X, y):
        self.value_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


class ConstantBaseline:
    """Predicts a fixed constant, ignoring both features and the training targets.

    Used for the kappa_c baseline: kappa is the mean log2 activity of the training
    ACTIVES, and is exactly the predictor that block 3's R_hi is calibrated against.
    """

    def __init__(self, value: float):
        self.value = float(value)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)
