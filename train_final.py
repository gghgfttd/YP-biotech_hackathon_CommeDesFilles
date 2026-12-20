"""Train the final per-cell models on the whole training split and save them.

This is the training half of the submission deliverable; `inference.py` is the
other half and never trains anything. The two are kept apart on purpose: the
organisers run inference on a benchmark we have never seen, so that step has to
be cheap, deterministic and free of any dependency on the training table.

One model per cell type, each fitted on every row where THAT cell type was
measured. Rows with a missing measurement are dropped, never imputed: the 88
rows without a hepa reading are informative missingness (they are the most
active elsewhere), and inventing a value for them would teach the hepa model a
number nobody measured.

Everything `inference.py` needs to rebuild the exact same feature matrix is
written next to the weights in models/manifest.json -- feature configuration,
the exact column order, row counts and library versions.

Usage:
    python train_final.py                       # ensemble: per-cell + pooled
    python train_final.py --separate-only       # fallback: per-cell models only
    python train_final.py --no-common           # ensemble without the shared head
    python train_final.py --alpha 0.4 --w-common 0.3
    python train_final.py --no-calibration      # ensemble without block-3 calibration
    python train_final.py --cells hepa --model-dir models_hepa/   # bonus specialist
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib        # ships with scikit-learn; not an extra dependency
import numpy as np
import pandas as pd

from src.config import ACTIVITY_THRESHOLD, CELL_TYPES, PROJECT_ROOT, TRAIN_TSV
from src.cv import check_feature_frame, cross_validate, load_train, make_folds
from src.features import build_features
from src.metrics import R_HI, R_LO
from src.models import make_gbm
from src.pooled import CELL_COLS, build_long

#: where the weights and the manifest go
MODEL_DIR = PROJECT_ROOT / "models"
MANIFEST_NAME = "manifest.json"

#: feature configuration of the best recorded GBM run (gbm_k15: 1366 columns).
#: 03_actives.ipynb measured `pos` and `motif` on the actives and found no gain
#: beyond the seed-to-seed spread, so the default stays at k-mers alone.
DEFAULT_GROUPS = ("kmer",)
DEFAULT_KS = (1, 2, 3, 4, 5)

#: weight of the three separate models in the ensemble; the pooled model gets
#: the rest. 06_pooled.ipynb swept this on out-of-fold predictions: the blend
#: beats either component on its own (35.82 at alpha = 0.4, 35.80 at 0.5, against
#: 35.07 for the separate models and 35.25 for the pooled one, threshold 0.51).
#: 0.5 rather than the measured optimum 0.4 on purpose -- the curve is flat
#: between them, and the midpoint is not a tuned parameter, so it cannot be
#: over-fitted to the training folds.
DEFAULT_ALPHA = 0.5

POOLED_MODEL_FILE = "model_pooled.joblib"

#: the pooled model carries three tasks at once, so it needs more capacity than
#: the per-cell models; with make_gbm's defaults it scores significantly WORSE
#: than three separate models (34.01 against 35.07).
POOLED_OVERRIDES = {"max_iter": 600, "max_leaf_nodes": 31}

#: weight of the shared cross-cell component added to every cell's log2.
#: 09_common_head.ipynb swept it: block 4 is invariant by construction (the term
#: cancels in y_c - y_c', verified bitwise at every w and seed), block 2 rises
#: monotonically, and the paired test is significant from w = 0.1 to 0.7.
#: 0.4 is the middle of the 0.3-0.5 plateau, not the measured maximum (w = 1.0
#: scores higher but its spread grows faster than the gain and paired
#: significance is lost), so it is not a value tuned on the out-of-fold folds.
DEFAULT_W_COMMON = 0.4


def head_filename(cell: str) -> str:
    return f"model_head_{cell}.joblib"


def model_filename(cell: str) -> str:
    return f"model_{cell}.joblib"


def _versions() -> dict:
    """Library versions, so a manifest can be matched against the environment."""
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "joblib"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:       # pragma: no cover - env-specific
            out[pkg] = None
    return out


def train_final(df: pd.DataFrame,
                groups=DEFAULT_GROUPS,
                ks=DEFAULT_KS,
                model_dir: Path | None = None,
                model_factory=None,
                pooled_factory=None,
                alpha: float = DEFAULT_ALPHA,
                pooled: bool = True,
                head_factory=None,
                w_common: float = DEFAULT_W_COMMON,
                common: bool = True,
                calibrate: bool = True,
                cells=None,
                verbose: bool = True) -> dict:
    """Fit one model per cell type on all measured rows and write models/.

    `df` is the training table indexed by guid, carrying `sequence` and the
    three log2 targets. Returns the manifest that was written.

    Two components are fitted:

    * three per-cell models, each on every row where that cell was measured;
    * one pooled model in the long format -- a row per (sequence, cell), the
      cell type one-hot encoded -- fitted on all 4970 measurements at once.

    inference.py averages them with `alpha`. Pass pooled=False to train only
    the three separate models, which reproduces the earlier single-component
    behaviour exactly.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if w_common < 0.0:
        raise ValueError(f"w_common must be non-negative, got {w_common}")

    # `cells` serves the bonus task: a specialist fitted on ONE organiser-named
    # cell type. The main submission trains all three and leaves this None.
    cells_to_train = list(cells) if cells is not None else list(CELL_TYPES)
    unknown = [c for c in cells_to_train if c not in CELL_TYPES]
    if unknown:
        raise ValueError(
            f"unknown cell type(s) {unknown}; the known types are {list(CELL_TYPES)}"
        )
    if not cells_to_train:
        raise ValueError("no cell types requested; pass at least one of "
                         f"{list(CELL_TYPES)}")
    specialist = len(cells_to_train) < len(CELL_TYPES)
    if specialist:
        # all three describe relations BETWEEN cell types, so none is meaningful
        # when only one of them is being modelled: the pooled model and the
        # shared component by construction, and the calibration because its
        # whole point is one slope shared ACROSS cell types
        pooled, common, calibrate = False, False, False
        if verbose:
            print(f"specialist run: {cells_to_train} only; pooled model and "
                  "common component are not applicable and are skipped")
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    groups, ks = list(groups), list(ks)
    model_factory = model_factory if model_factory is not None else make_gbm()
    pooled_factory = (pooled_factory if pooled_factory is not None
                      else make_gbm(**POOLED_OVERRIDES))
    head_factory = head_factory if head_factory is not None else make_gbm()

    if "sequence" not in df.columns:
        raise ValueError("training table has no `sequence` column")

    t0 = time.perf_counter()
    X = build_features(df["sequence"], groups=groups, ks=tuple(ks))
    t_features = time.perf_counter() - t0
    # the same leakage guard the cross-validation uses: no targets, no cluster,
    # no family/taxonomy, no NaN, no inf
    check_feature_frame(X)
    if not X.index.equals(df.index):
        raise ValueError("feature matrix is not aligned to the training table by guid")

    if verbose:
        print(f"features: {X.shape[0]} x {X.shape[1]}  groups={groups} ks={ks}  "
              f"({t_features:.1f}s)")

    model_name = getattr(model_factory, "model_name", None)
    model_params = getattr(model_factory, "params", None)

    cells: dict[str, dict] = {}
    t_fit_total = 0.0
    for cell in cells_to_train:
        target = f"log2_{cell}"
        y = df[target]
        # measured rows only -- a missing measurement is dropped, never imputed
        measured = y.notna().to_numpy()
        n_dropped = int((~measured).sum())

        t0 = time.perf_counter()
        model = model_factory()
        model.fit(X.to_numpy(dtype=float)[measured], y.to_numpy(dtype=float)[measured])
        seconds = time.perf_counter() - t0
        t_fit_total += seconds

        path = model_dir / model_filename(cell)
        joblib.dump(model, path)

        y_measured = y.to_numpy(dtype=float)[measured]
        cells[cell] = {
            "target": target,
            "model_file": model_filename(cell),
            "n_rows_trained": int(measured.sum()),
            "n_rows_dropped_unmeasured": n_dropped,
            "n_active": int((y_measured > 0.0).sum()),
            "seconds": round(seconds, 1),
        }
        if verbose:
            print(f"  {cell:7} fitted on {int(measured.sum()):5} rows "
                  f"({n_dropped} dropped, {cells[cell]['n_active']} active)  "
                  f"-> {path.name}  ({seconds:.1f}s)")

    ensemble = None
    if pooled:
        # long format: one row per (sequence, cell) that was actually measured
        X_long, meta = build_long(X, df)
        t0 = time.perf_counter()
        pooled_model = pooled_factory()
        pooled_model.fit(X_long.to_numpy(dtype=float),
                         meta["y"].to_numpy(dtype=float))
        pooled_seconds = time.perf_counter() - t0
        t_fit_total += pooled_seconds
        joblib.dump(pooled_model, model_dir / POOLED_MODEL_FILE)

        ensemble = {
            "alpha": float(alpha),
            "note": ("final = alpha * per-cell model + (1 - alpha) * pooled model, "
                     "on log2 before converting to the submitted ratio"),
            "pooled_model_file": POOLED_MODEL_FILE,
            "pooled_model": {
                "name": getattr(pooled_factory, "model_name", None),
                "params": getattr(pooled_factory, "params", None),
            },
            # wide features PLUS the one-hot cell columns, in this exact order
            "pooled_feature_columns": list(X_long.columns),
            "n_pooled_features": int(X_long.shape[1]),
            "cell_columns": list(CELL_COLS),
            "n_rows_trained": int(len(X_long)),
            "rows_per_cell": {c: int((meta["cell"] == c).sum()) for c in CELL_TYPES},
            "seconds": round(pooled_seconds, 1),
        }
        if verbose:
            print(f"  pooled  fitted on {len(X_long):5} long rows x "
                  f"{X_long.shape[1]} cols -> {POOLED_MODEL_FILE}  "
                  f"({pooled_seconds:.1f}s)")
            print(f"  ensemble: alpha = {alpha} "
                  f"(per-cell {alpha:.2f} / pooled {1 - alpha:.2f})")
    elif verbose:
        why = ("not applicable to a specialist" if specialist
               else "--separate-only")
        print(f"  pooled model SKIPPED ({why}): "
              "inference will use the per-cell models alone")

    common_head = None
    if common and w_common > 0.0:
        common_head = _train_common_heads(
            X, df, model_dir, head_factory, w_common, verbose=verbose)
        t_fit_total += common_head["seconds"]
    elif verbose:
        if specialist:
            why = "not applicable to a specialist"
        elif not common:
            why = "--no-common"
        else:
            why = "w_common = 0"
        print(f"  common head SKIPPED ({why})")

    calibration = None
    if calibrate:
        calibration = _fit_calibration(
            X, df, model_factory, pooled_factory, alpha, common_head, w_common,
            model_dir, verbose=verbose)
        if calibration is not None:
            t_fit_total += calibration["seconds"]
    elif verbose:
        why = "not applicable to a specialist" if specialist else "--no-calibration"
        print(f"  calibration SKIPPED ({why})")

    # the head OOF frame was only needed to fit the calibration
    if common_head is not None:
        common_head.pop("_head_oof", None)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(df)),
        "feature_config": {"groups": groups, "ks": ks},
        "n_features": int(X.shape[1]),
        # the exact column order the models were fitted on; inference.py refuses
        # to predict unless its own matrix reproduces this list position for position
        "feature_columns": list(X.columns),
        "model": {"name": model_name, "params": model_params},
        "cells": cells,
        "specialist": specialist,
        "ensemble": ensemble,
        "common_head": common_head,
        "calibration": calibration,
        "versions": _versions(),
    }
    (model_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )

    if verbose:
        print(f"wrote {model_dir / MANIFEST_NAME}")
        print(f"total: features {t_features:.1f}s + fit {t_fit_total:.1f}s "
              f"= {t_features + t_fit_total:.1f}s")
    return manifest


def _folds_for(df: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    """Fold assignment for `df`, preferring the project's committed split.

    For the real training table data/processed/folds.csv IS the canonical split
    every experiment in the journal used, so the statistics and the calibration
    are fitted on exactly the folds their numbers were measured on. Any other
    table (a subset, a synthetic one in the tests) is not covered by that file,
    so a fresh split is written next to the weights instead.
    """
    try:
        return make_folds(df)
    except Exception:
        return make_folds(df, folds_csv=Path(model_dir) / "_folds.csv", force=True)


def _head_stats(X: pd.DataFrame, df: pd.DataFrame, head_factory,
                model_dir: Path, verbose: bool = True) -> tuple[dict, str, pd.DataFrame | None]:
    """Mean and sd of each head's predictions, for standardising on new data.

    These have to be FIXED numbers stored here, not recomputed per input file:
    standardising against the batch would make one sequence's prediction depend
    on which other sequences were submitted with it.

    They are measured OUT OF FOLD, because that is the regime they must
    describe -- a head predicting sequences it has never seen. In-sample
    predictions of a gradient-boosted model are measurably wider (this project's
    heads: x1.16, x1.14 and x1.52 for mtubes, tcell and hepa), so in-sample
    statistics would shrink the component below the weight it was calibrated at,
    and unevenly across cell types. Tables without a `cluster` column cannot be
    folded; those fall back to in-sample statistics, and the manifest records
    which was used.
    """
    try:
        folded = _folds_for(df, model_dir)
        oof = cross_validate(
            head_factory, X, folded, verbose=False,
            row_mask={t: (folded[t] > ACTIVITY_THRESHOLD).fillna(False) for t in
                      [f"log2_{c}" for c in CELL_TYPES]},
        )
        stats = {c: {"mean": float(oof[f"log2_{c}"].mean()),
                     "sd": float(oof[f"log2_{c}"].std())} for c in CELL_TYPES}
        # the OOF frame is handed back so the calibration step can reuse it
        # instead of repeating the same cross-validation
        return stats, "oof", oof
    except Exception as exc:                       # no cluster column, too few rows, ...
        if verbose:
            print(f"    out-of-fold statistics unavailable ({type(exc).__name__}: "
                  f"{exc}); falling back to in-sample")
        values = X.to_numpy(dtype=float)
        stats = {}
        for cell in CELL_TYPES:
            target = f"log2_{cell}"
            rows = (df[target] > ACTIVITY_THRESHOLD).fillna(False).to_numpy()
            if rows.sum() == 0:
                raise ValueError(
                    f"no active rows for {cell}; the shared component cannot be "
                    "built. Pass common=False (--no-common)."
                )
            model = head_factory()
            model.fit(values[rows], df[target].to_numpy(dtype=float)[rows])
            pred = model.predict(values)
            stats[cell] = {"mean": float(np.mean(pred)), "sd": float(np.std(pred, ddof=1))}
        return stats, "insample", None


def _train_common_heads(X: pd.DataFrame, df: pd.DataFrame, model_dir: Path,
                        head_factory, w_common: float, verbose: bool = True) -> dict:
    """Fit one head per cell on that cell's ACTIVES, and store it with its stats.

    "Active" is the leaflet's definition, read from the measured log2 (> 0),
    never from the active_* column and never from a prediction.

    The three heads feed ONE shared component added identically to all three
    cell types, so the pairwise differences block 4 is scored on are untouched.
    """
    t0 = time.perf_counter()
    values = X.to_numpy(dtype=float)
    stats, source, head_oof = _head_stats(X, df, head_factory, model_dir,
                                          verbose=verbose)

    n_actives = {}
    for cell in CELL_TYPES:
        target = f"log2_{cell}"
        rows = (df[target] > ACTIVITY_THRESHOLD).fillna(False).to_numpy()
        n_actives[cell] = int(rows.sum())
        if n_actives[cell] == 0:
            raise ValueError(
                f"no active rows for {cell} (log2 > {ACTIVITY_THRESHOLD}), so its "
                "head cannot be fitted and the shared component cannot be built. "
                "Pass common=False (--no-common) to train without it."
            )
        model = head_factory()
        model.fit(values[rows], df[target].to_numpy(dtype=float)[rows])
        joblib.dump(model, model_dir / head_filename(cell))

    seconds = time.perf_counter() - t0
    mean_sd = float(np.mean([stats[c]["sd"] for c in CELL_TYPES]))

    if verbose:
        print(f"  heads   fitted on actives only "
              f"({', '.join(f'{c} {n_actives[c]}' for c in CELL_TYPES)})  "
              f"-> model_head_*.joblib  ({seconds:.1f}s)")
        print(f"  common component: w = {w_common}, statistics from {source}, "
              f"mean(sd) = {mean_sd:.4f}")

    return {
        "w": float(w_common),
        "note": ("y_c = base_c + w * mean(sd) * mean_c[(m_c - mean_c) / sd_c]; "
                 "the same value is added to all three cell types, so the "
                 "differences y_c - y_c' that block 4 scores are unchanged"),
        "head_files": {c: head_filename(c) for c in CELL_TYPES},
        "model": {"name": getattr(head_factory, "model_name", None),
                  "params": getattr(head_factory, "params", None)},
        # heads take the SAME wide feature matrix as the per-cell models
        "feature_columns": list(X.columns),
        "n_features": int(X.shape[1]),
        "stats_source": source,
        "stats": stats,
        "mean_sd": mean_sd,
        "n_actives_trained": n_actives,
        "seconds": round(seconds, 1),
        "_head_oof": head_oof,          # stripped before the manifest is written
    }


def common_shift(head_oof: pd.DataFrame, stats: dict, w: float) -> pd.Series:
    """The shared cross-cell term, from head predictions and the stored stats."""
    z = [(head_oof[f"log2_{c}"] - stats[c]["mean"]) / stats[c]["sd"] for c in CELL_TYPES]
    common = pd.concat(z, axis=1).mean(axis=1, skipna=True)
    mean_sd = float(np.mean([stats[c]["sd"] for c in CELL_TYPES]))
    return float(w) * mean_sd * common


def fit_shared_slope(pred: pd.DataFrame, df: pd.DataFrame) -> tuple[float, dict]:
    """One shared slope s and a per-cell offset a_c, in closed form.

        min over s, a_c of  sum_c sum_{i in A_c} (a_c + s * yhat_ic - y_ic)^2

    For a fixed s the best offset is a_c = mean(y) - s * mean(yhat) on that
    cell's actives; substituting leaves a one-dimensional quadratic whose
    solution is the within-cell covariance pooled over the three cell types,
    divided by the within-cell variance. No optimiser, no starting point, no
    convergence to check.

    Why ONE slope rather than one per cell: y_c - y_c' maps to
    s*(y_c - y_c') + (a_c - a_c'), a positive affine function, so Spearman --
    and therefore block 4 -- cannot move. A per-cell slope breaks exactly that
    (measured: block 4 16.2 -> 12.8), and five per-fold maps break it too
    (measured: -0.72 overall). 10_calibration.ipynb has both measurements.

    Actives are the leaflet's: measured log2 > 0, never the active_* column.
    """
    num = den = 0.0
    means = {}
    for cell in CELL_TYPES:
        target = f"log2_{cell}"
        rows = (df[target] > ACTIVITY_THRESHOLD).fillna(False).to_numpy()
        if rows.sum() < 2:
            raise ValueError(f"fewer than two active rows for {cell}; "
                             "calibration cannot be fitted")
        x = pred.loc[rows, target].to_numpy(dtype=float)
        y = df.loc[rows, target].to_numpy(dtype=float)
        means[cell] = (float(x.mean()), float(y.mean()), int(rows.sum()))
        num += float(((x - x.mean()) * (y - y.mean())).sum())
        den += float(((x - x.mean()) ** 2).sum())

    if den <= 0:
        raise ValueError("no variance in the predictions on actives")
    slope = num / den
    if slope <= 0:
        raise ValueError(
            f"fitted slope is {slope:.4f}, not positive; a non-positive slope "
            "would reverse the ranking and is refused. Pass --no-calibration."
        )
    offsets = {c: means[c][1] - slope * means[c][0] for c in CELL_TYPES}
    return float(slope), offsets


def r_hi_local(df: pd.DataFrame, cell: str) -> float:
    """RMSE of the constant predictor (mean log2 of the actives) on those actives.

    DIAGNOSTIC ONLY, recorded for reference. The official R_hi in src/metrics.py
    is computed on the benchmark's actives, which are narrower than ours, and is
    the one the organisers score with. Both are kept so a reader can see why the
    journal shows block 3 = 0 even where the calibration clearly helped.
    """
    y = df.loc[(df[f"log2_{cell}"] > ACTIVITY_THRESHOLD).fillna(False),
               f"log2_{cell}"].to_numpy(dtype=float)
    return float(np.sqrt(np.mean((y - y.mean()) ** 2)))


def _fit_calibration(X: pd.DataFrame, df: pd.DataFrame, model_factory,
                     pooled_factory, alpha: float,
                     common_head: dict | None, w_common: float,
                     model_dir: Path, verbose: bool = True) -> dict | None:
    """Fit (s, a_c) on an out-of-fold reconstruction of the final predictor.

    The map must be fitted on predictions for sequences the models have NOT
    seen, otherwise the slope is estimated against over-fitted spread and comes
    out too small. That means cross-validating every component of the submission
    -- per-cell, pooled and (reusing the heads' OOF) the shared component -- so
    this step is the expensive one, about five minutes.
    """
    from src.pooled import build_long, cross_validate_long

    t0 = time.perf_counter()
    try:
        folded = _folds_for(df, model_dir)
        per_cell_oof = cross_validate(model_factory, X, folded, verbose=False)
        X_long, meta = build_long(X, folded)
        pooled_oof = cross_validate_long(pooled_factory, X_long, meta, folded.index,
                                         verbose=False)
        base = alpha * per_cell_oof + (1.0 - alpha) * pooled_oof
        if common_head is not None and common_head.get("_head_oof") is not None:
            base = base.add(
                common_shift(common_head["_head_oof"], common_head["stats"], w_common),
                axis=0)
    except Exception as exc:
        if verbose:
            print(f"    calibration SKIPPED: out-of-fold base unavailable "
                  f"({type(exc).__name__}: {exc})")
        return None

    slope, offsets = fit_shared_slope(base, df)
    seconds = time.perf_counter() - t0

    detail = {}
    for cell in CELL_TYPES:
        target = f"log2_{cell}"
        rows = (df[target] > ACTIVITY_THRESHOLD).fillna(False).to_numpy()
        y = df.loc[rows, target].to_numpy(dtype=float)
        before = base.loc[rows, target].to_numpy(dtype=float)
        after = offsets[cell] + slope * before
        detail[cell] = {
            "n_active": int(rows.sum()),
            "rmse_before": float(np.sqrt(np.mean((before - y) ** 2))),
            "rmse_after": float(np.sqrt(np.mean((after - y) ** 2))),
            "r_hi_local": r_hi_local(df, cell),
        }

    if verbose:
        print(f"  calibration: s = {slope:.4f}, offsets "
              f"{ {c: round(offsets[c], 3) for c in CELL_TYPES} }  ({seconds:.1f}s)")
        for cell in CELL_TYPES:
            d = detail[cell]
            print(f"    {cell:7} RMSE on actives {d['rmse_before']:6.3f} -> "
                  f"{d['rmse_after']:6.3f}   (R_hi_local {d['r_hi_local']:.3f}, "
                  f"official R_hi {R_HI[cell]:.3f})")

    return {
        "slope": slope,
        "offsets": offsets,
        "note": ("y_c -> a_c + s * y_c with ONE shared s > 0, applied after the "
                 "ensemble and the common component and before the ratio. Blocks "
                 "1, 2 and 4 are rank based and a positive affine map leaves them "
                 "bit for bit unchanged; only block 3 moves."),
        "source": "oof",
        "per_cell": detail,
        "official_r_hi": dict(R_HI),
        "r_lo": R_LO,
        "seconds": round(seconds, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, default=TRAIN_TSV,
                    help="training TSV (default: data/raw/WinOmicsHack_YP_IRES_train.tsv)")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                    help="where to write the weights and manifest.json (default: models/)")
    ap.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS),
                    help="feature groups to build (default: kmer)")
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS),
                    help="k-mer sizes (default: 1 2 3 4 5)")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                    help=f"weight of the per-cell models in the ensemble "
                         f"(default: {DEFAULT_ALPHA}; 1.0 = per-cell only)")
    ap.add_argument("--w-common", type=float, default=DEFAULT_W_COMMON,
                    help=f"weight of the shared cross-cell component "
                         f"(default: {DEFAULT_W_COMMON}; 0 disables it)")
    ap.add_argument("--no-common", action="store_true",
                    help="skip the three heads and the shared component")
    ap.add_argument("--no-calibration", action="store_true",
                    help="skip the shared-slope calibration of block 3")
    ap.add_argument("--cells", nargs="+", default=None, choices=list(CELL_TYPES),
                    help="bonus task: train a specialist on these cell types only "
                         "(default: all three, the main submission)")
    ap.add_argument("--separate-only", action="store_true",
                    help="train only the three per-cell models: no pooled model "
                         "and no common heads; the fallback if anything goes "
                         "wrong with the ensemble")
    a = ap.parse_args(argv)

    df = load_train(a.train)
    print(f"train: {len(df)} rows from {a.train}")
    train_final(df, groups=a.groups, ks=a.ks, model_dir=a.model_dir,
                alpha=a.alpha, pooled=not a.separate_only,
                w_common=a.w_common,
                common=not (a.separate_only or a.no_common),
                calibrate=not (a.separate_only or a.no_calibration),
                cells=a.cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
