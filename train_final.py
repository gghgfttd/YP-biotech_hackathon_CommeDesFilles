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
    python train_final.py --alpha 0.4           # other ensemble weight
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

from src.config import CELL_TYPES, PROJECT_ROOT, TRAIN_TSV
from src.cv import check_feature_frame, load_train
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
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    groups, ks = list(groups), list(ks)
    model_factory = model_factory if model_factory is not None else make_gbm()
    pooled_factory = (pooled_factory if pooled_factory is not None
                      else make_gbm(**POOLED_OVERRIDES))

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
    for cell in CELL_TYPES:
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
        print("  pooled model SKIPPED (--separate-only): "
              "inference will use the three per-cell models alone")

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
        "ensemble": ensemble,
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
    ap.add_argument("--separate-only", action="store_true",
                    help="train only the three per-cell models, no pooled model; "
                         "the fallback if anything goes wrong with the ensemble")
    a = ap.parse_args(argv)

    df = load_train(a.train)
    print(f"train: {len(df)} rows from {a.train}")
    train_final(df, groups=a.groups, ks=a.ks, model_dir=a.model_dir,
                alpha=a.alpha, pooled=not a.separate_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
