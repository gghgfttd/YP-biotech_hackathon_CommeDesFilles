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
    python train_final.py                       # defaults: the best GBM run
    python train_final.py --model-dir models/ --groups kmer --ks 1 2 3 4 5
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

#: where the weights and the manifest go
MODEL_DIR = PROJECT_ROOT / "models"
MANIFEST_NAME = "manifest.json"

#: feature configuration of the best recorded GBM run (gbm_k15: 1366 columns).
#: 03_actives.ipynb measured `pos` and `motif` on the actives and found no gain
#: beyond the seed-to-seed spread, so the default stays at k-mers alone.
DEFAULT_GROUPS = ("kmer",)
DEFAULT_KS = (1, 2, 3, 4, 5)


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
                verbose: bool = True) -> dict:
    """Fit one model per cell type on all measured rows and write models/.

    `df` is the training table indexed by guid, carrying `sequence` and the
    three log2 targets. Returns the manifest that was written.
    """
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    groups, ks = list(groups), list(ks)
    model_factory = model_factory if model_factory is not None else make_gbm()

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
    a = ap.parse_args(argv)

    df = load_train(a.train)
    print(f"train: {len(df)} rows from {a.train}")
    train_final(df, groups=a.groups, ks=a.ks, model_dir=a.model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
