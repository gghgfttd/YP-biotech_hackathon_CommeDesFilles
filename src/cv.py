"""Cross-validation for the IRES regression task.

Team convention: every table is indexed by `guid` and row order is not
meaningful. Frames handed in here are aligned by guid, not by position.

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
from sklearn.pipeline import Pipeline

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
    TRAIN_TSV,
)
from src.utils import align_to_index, describe_index_mismatch

N_SPLITS = 5
STRATIFY_COL = "active_mtubes"
PROCESSED_DIR = DATA_DIR / "processed"

# The original split, written before folds became seed-aware. It IS the
# default-seed split, so it keeps being used for seed == RANDOM_STATE and every
# result produced before repeated CV stays reproducible bit for bit.
FOLDS_CSV = PROCESSED_DIR / "folds.csv"


def folds_path(seed: int = RANDOM_STATE) -> Path:
    """Where the fold assignment for `seed` lives.

    seed == RANDOM_STATE maps to the pre-existing data/processed/folds.csv when
    that file is present, so older experiments keep the exact same folds.
    """
    seeded = PROCESSED_DIR / f"folds_seed{seed}.csv"
    if seed == RANDOM_STATE and not seeded.exists() and FOLDS_CSV.exists():
        return FOLDS_CSV
    return seeded

# never allowed into the feature matrix: the targets themselves, anything derived
# from them, the CV group and the analysis-only metadata.
LEAKY_COLS = set(TARGETS) | set(REL_COLS) | set(ACTIVE_COLS) | set(META_COLS) | {
    CV_GROUP_COL, "fold", "n_celltypes_active", "n_celltypes_measured", SEQ_COL, ID_COL,
}


def _ensure_guid_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by guid, accepting either a guid column or a guid index."""
    if df.index.name == ID_COL:
        out = df.copy()
    elif ID_COL in df.columns:
        out = df.set_index(ID_COL)
    else:
        raise ValueError(
            f"df must be indexed by {ID_COL!r} or carry a {ID_COL!r} column; "
            f"index name is {df.index.name!r}, columns are {list(df.columns)[:8]}"
        )
    dup = out.index[out.index.duplicated()].unique()
    if len(dup):
        raise ValueError(f"df has {len(dup)} duplicated {ID_COL}(s), e.g. {list(dup[:5])}")
    return out


def load_train(path: Path | None = None) -> pd.DataFrame:
    """Read the training TSV and return it indexed by `guid`.

    Fails if any guid repeats: the whole pipeline aligns tables by guid, so a
    duplicate would make that alignment ambiguous rather than merely untidy.
    """
    path = Path(path) if path is not None else TRAIN_TSV
    df = pd.read_csv(path, sep="\t")

    if ID_COL not in df.columns:
        raise ValueError(f"{path} has no {ID_COL!r} column; columns are {list(df.columns)}")

    dup = df[ID_COL][df[ID_COL].duplicated()].unique()
    if len(dup):
        raise ValueError(
            f"{path} has {len(dup)} duplicated {ID_COL}(s), e.g. {list(dup[:5])}; "
            "guids must be unique because every table is aligned by guid."
        )
    if df[ID_COL].isna().any():
        raise ValueError(f"{path} has {int(df[ID_COL].isna().sum())} missing {ID_COL} value(s)")

    return df.set_index(ID_COL)


def make_folds(df: pd.DataFrame, folds_csv: Path | None = None,
               force: bool = False, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Attach a `fold` column to `df`.

    `df` may be indexed by guid already, or still carry a `guid` column. The
    result is always indexed by guid.

    `seed` picks the split. Each seed gets its own file,
    data/processed/folds_seed{seed}.csv (columns guid, cluster, fold), written
    the first time and read afterwards, mapping BY GUID rather than by row
    position. The default seed keeps using the original data/processed/folds.csv
    so previously recorded results are unchanged. Pass force=True to recompute
    and overwrite.

    Repeating CV over several seeds is how a real improvement is told apart from
    fold noise: see run_repeated() in src/models.py.
    """
    folds_csv = Path(folds_csv) if folds_csv is not None else folds_path(seed)
    out = _ensure_guid_index(df)

    if folds_csv.exists() and not force:
        stored = pd.read_csv(folds_csv)
        mapping = stored.set_index(ID_COL)["fold"]
        missing = out.index.difference(mapping.index)
        if len(missing):
            raise ValueError(
                f"{folds_csv} is missing {len(missing)} guid(s) present in df, "
                f"e.g. {list(missing[:5])}; delete the file or call "
                "make_folds(..., force=True) to rebuild."
            )
        # mapped BY GUID, never by position
        out["fold"] = mapping.reindex(out.index).to_numpy(dtype=int)
        return out

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=seed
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
    out.reset_index()[[ID_COL, CV_GROUP_COL, "fold"]].to_csv(folds_csv, index=False)
    print(f"wrote {folds_csv} ({len(out)} rows, {N_SPLITS} folds, seed={seed})")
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
    """Fail loudly if the feature matrix is unusable.

    Rejects leaky columns, non-numeric columns, and NaN/inf values. A silent NaN
    would propagate into the fitted model; an inf would make most estimators
    raise far from the real cause. Both are reported with the offending columns.
    """
    bad = sorted(set(features_df.columns) & LEAKY_COLS)
    if bad:
        raise ValueError(f"leaky columns in features_df: {bad}")
    non_numeric = [c for c in features_df.columns
                   if not pd.api.types.is_numeric_dtype(features_df[c])]
    if non_numeric:
        raise ValueError(f"non-numeric feature columns: {non_numeric}")

    nan_counts = features_df.isna().sum()
    nan_cols = {c: int(n) for c, n in nan_counts.items() if n > 0}
    if nan_cols:
        raise ValueError(
            f"NaN values in features_df, column -> count: {nan_cols}. "
            "Impute or drop them before cross_validate."
        )

    numeric = features_df.to_numpy(dtype=float)
    inf_per_col = np.isinf(numeric).sum(axis=0)
    inf_cols = {c: int(n) for c, n in zip(features_df.columns, inf_per_col) if n > 0}
    if inf_cols:
        raise ValueError(
            f"infinite values in features_df, column -> count: {inf_cols}. "
            "Check for divide-by-zero or log of zero in the feature code."
        )


def _fit(model, X, y, weight=None):
    """model.fit(X, y), passing sample weights through a Pipeline if there is one.

    A bare estimator takes `sample_weight=`; a Pipeline routes fit parameters to
    its steps by name, so the weight has to be addressed to the final step.
    """
    if weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        last = model.steps[-1][0]
        return model.fit(X, y, **{f"{last}__sample_weight": weight})
    try:
        return model.fit(X, y, sample_weight=weight)
    except TypeError as exc:
        raise TypeError(
            f"{type(model).__name__}.fit() does not accept sample_weight, but "
            "cross_validate was given weights. Use an estimator that supports "
            "weighting, or drop the sample_weight argument."
        ) from exc


def cross_validate(model_factory, features_df: pd.DataFrame, df: pd.DataFrame,
                   targets=None, row_mask=None, sample_weight=None,
                   verbose: bool = True) -> pd.DataFrame:
    """Out-of-fold predictions for every row and every target.

    model_factory() must return a fresh unfitted estimator with .fit(X, y) and
    .predict(X); it is called once per (fold, target), so no state leaks between
    folds. Rows whose target is NaN are skipped for that target, both when
    fitting and when predicting -- the OOF value stays NaN.

    row_mask: optional {target: boolean array or Series of len(df)}. Where given,
    the training set for that target is further restricted to rows the mask marks
    True, on top of "target is not NaN" and "not in this fold". The mask is NOT
    applied on the validation side: every row of the held-out fold is still
    predicted, so the out-of-fold frame stays comparable across configurations.
    Targets absent from the dict, and row_mask=None, keep the default behaviour.

    sample_weight: optional {target: array or Series of len(df)} of per-row
    weights, aligned by guid like everything else. Only the TRAINING slice of
    each fold is weighted -- the held-out fold is predicted and scored unweighted,
    because the leaflet weights no sequence above another. Weighting the
    validation side would move the score without the model having improved.
    Weights must be finite and non-negative. sample_weight=None fits exactly as
    before, so every result recorded without it is reproduced bit for bit.

    `features_df` is aligned to `df` BY GUID: the same guids in a different
    order are realigned silently, a different set of guids raises ValueError.

    Returns a DataFrame indexed by guid, with one column per target.
    """
    targets = list(targets) if targets is not None else list(TARGETS)
    df = _ensure_guid_index(df)
    if "fold" not in df.columns:
        raise ValueError("df has no `fold` column -- call make_folds(df) first")

    # same guids in a different order is fine and is silently realigned; a
    # different set of guids is an error naming what is missing on each side.
    features_df = align_to_index(features_df, df.index, "features_df", ref_name="df")
    check_feature_frame(features_df)

    masks: dict[str, np.ndarray] = {}
    if row_mask is not None:
        if not isinstance(row_mask, dict):
            raise ValueError(
                f"row_mask must be a dict {{target: boolean mask}}, got {type(row_mask).__name__}"
            )
        unknown = sorted(set(row_mask) - set(targets))
        if unknown:
            raise ValueError(
                f"row_mask has entries for targets not being fitted: {unknown}; "
                f"targets are {targets}"
            )
        for tgt, m in row_mask.items():
            if isinstance(m, pd.Series):
                # aligned by guid, so a reordered mask is accepted
                arr = align_to_index(m, df.index, f"row_mask[{tgt!r}]",
                                     ref_name="df").to_numpy()
            else:
                arr = np.asarray(m)
            if arr.ndim != 1 or len(arr) != len(df):
                raise ValueError(
                    f"row_mask[{tgt!r}] has shape {arr.shape}, expected a 1-D mask "
                    f"of length {len(df)} (len(df))."
                )
            if arr.dtype != bool:
                raise ValueError(
                    f"row_mask[{tgt!r}] has dtype {arr.dtype}, expected bool."
                )
            masks[tgt] = arr

    weights: dict[str, np.ndarray] = {}
    if sample_weight is not None:
        if not isinstance(sample_weight, dict):
            raise ValueError(
                "sample_weight must be a dict {target: weights}, got "
                f"{type(sample_weight).__name__}"
            )
        unknown = sorted(set(sample_weight) - set(targets))
        if unknown:
            raise ValueError(
                f"sample_weight has entries for targets not being fitted: {unknown}; "
                f"targets are {targets}"
            )
        for tgt, w in sample_weight.items():
            if isinstance(w, pd.Series):
                # aligned by guid, so a reordered weight vector is accepted
                arr = align_to_index(w, df.index, f"sample_weight[{tgt!r}]",
                                     ref_name="df").to_numpy(dtype=float)
            else:
                arr = np.asarray(w, dtype=float)
            if arr.ndim != 1 or len(arr) != len(df):
                raise ValueError(
                    f"sample_weight[{tgt!r}] has shape {arr.shape}, expected a 1-D "
                    f"vector of length {len(df)} (len(df))."
                )
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"sample_weight[{tgt!r}] has "
                    f"{int((~np.isfinite(arr)).sum())} non-finite value(s)."
                )
            if (arr < 0).any():
                raise ValueError(
                    f"sample_weight[{tgt!r}] has {int((arr < 0).sum())} negative "
                    "value(s); weights must be non-negative."
                )
            weights[tgt] = arr

    X = features_df.to_numpy(dtype=float)
    oof = pd.DataFrame(np.nan, index=df.index, columns=targets, dtype=float)
    folds = np.sort(df["fold"].unique())

    for target in targets:
        y_all = df[target].to_numpy(dtype=float)
        has_y = np.isfinite(y_all)
        mask_arr = masks.get(target)
        weight_arr = weights.get(target)
        n_train_total = 0
        for k in folds:
            is_test = (df["fold"] == k).to_numpy()
            train_mask = (~is_test) & has_y      # NaN targets never used for fitting
            if mask_arr is not None:
                train_mask = train_mask & mask_arr   # row_mask narrows TRAIN only
            test_mask = is_test & has_y          # NaN targets never scored

            if train_mask.sum() == 0 or test_mask.sum() == 0:
                continue
            n_train_total += int(train_mask.sum())
            model = model_factory()
            # weights apply to the TRAINING slice only; the held-out fold is
            # predicted and scored unweighted
            _fit(model, X[train_mask], y_all[train_mask],
                 None if weight_arr is None else weight_arr[train_mask])
            oof.loc[test_mask, target] = model.predict(X[test_mask])

        if verbose:
            n = int(oof[target].notna().sum())
            extra = (f", train rows {n_train_total} after row_mask"
                     if mask_arr is not None else "")
            if weight_arr is not None:
                extra += (f", weights in [{weight_arr.min():.3g}, "
                          f"{weight_arr.max():.3g}]")
            print(f"  {target:12} out-of-fold predictions: {n}/{len(df)} "
                  f"({int(has_y.sum())} measured){extra}")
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
