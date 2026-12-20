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
        # both extra components describe relations BETWEEN cell types, so
        # neither is meaningful when only one of them is being modelled
        pooled, common = False, False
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


def _head_stats(X: pd.DataFrame, df: pd.DataFrame, head_factory,
                verbose: bool = True) -> tuple[dict, str]:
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
        folded = make_folds(df)
        oof = cross_validate(
            head_factory, X, folded, verbose=False,
            row_mask={t: (folded[t] > ACTIVITY_THRESHOLD).fillna(False) for t in
                      [f"log2_{c}" for c in CELL_TYPES]},
        )
        stats = {c: {"mean": float(oof[f"log2_{c}"].mean()),
                     "sd": float(oof[f"log2_{c}"].std())} for c in CELL_TYPES}
        return stats, "oof"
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
        return stats, "insample"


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
    stats, source = _head_stats(X, df, head_factory, verbose=verbose)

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
                cells=a.cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
