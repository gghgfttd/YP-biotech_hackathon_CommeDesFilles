"""Final models: fit on ALL available data once, save, and reuse for inference.

Cross-validation (src/cv.py) answers "how good is this configuration"; this
module answers "what do we submit". The two must stay in step: the feature
configuration recorded here is the one `inference.py` rebuilds at predict time,
and the saved manifest pins the exact column order, so a mismatch fails loudly
instead of silently feeding the model the wrong columns.

One model per cell type, each fitted on every row whose own target is measured
(the 88 rows without `log2_hepa` are dropped for hepa only, never imputed).

    python train_final.py                      # fit and save into models/
    from src.final_models import load_final_models, predict_log2
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import CELL_TYPES, PROJECT_ROOT, SEQ_COL, TARGETS
from src.cv import check_feature_frame, load_train
from src.features import build_features
from src.models import make_gbm

#: where train_final.py writes and inference.py reads by default
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

MANIFEST_NAME = "manifest.json"

#: The feature configuration the submitted models are built on. It is the one
#: measured in notebooks/02_models.ipynb (GBM, k-mers k = 1..5, 34.86 / 75).
#: Changing it here means retraining; inference reads it back from the manifest.
FEATURE_GROUPS_FINAL: tuple[str, ...] = ("kmer",)
KS_FINAL: tuple[int, ...] = (1, 2, 3, 4, 5)

#: log2 predictions are clipped to this before 2 ** x, so the submitted ratio is
#: always finite and strictly positive even if a model returns something wild.
#: 2 ** -60 ~ 8.7e-19 and 2 ** 60 ~ 1.2e18 both survive float64 and CSV round-trip.
LOG2_CLIP: float = 60.0


def build_matrix(sequences: Iterable[str] | Sequence[str] | pd.Series,
                 groups: Sequence[str] = FEATURE_GROUPS_FINAL,
                 ks: Sequence[int] = KS_FINAL) -> pd.DataFrame:
    """Feature matrix for `sequences`, in the configuration the final models use.

    Every feature is a function of its own sequence alone (see src/features.py),
    so building the matrix for train and for the submission set in separate
    calls cannot leak anything between them.
    """
    return build_features(sequences, groups=tuple(groups), ks=tuple(ks))


def model_path(cell: str, model_dir: Path | None = None) -> Path:
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    return model_dir / f"final_{cell}.joblib"


def fit_final_models(df: pd.DataFrame | None = None,
                     model_dir: Path | None = None,
                     model_factory=None,
                     groups: Sequence[str] = FEATURE_GROUPS_FINAL,
                     ks: Sequence[int] = KS_FINAL,
                     verbose: bool = True) -> dict:
    """Fit one model per cell type on all measured rows and save them.

    `df` defaults to the project training table, indexed by guid. `model_factory`
    defaults to make_gbm() -- a callable returning a fresh unfitted estimator,
    the same contract cross_validate() uses, so CV and the final fit cannot drift
    apart in what they train.

    Returns {"models": {cell: estimator}, "manifest": {...}}.
    """
    df = load_train() if df is None else df
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    model_factory = make_gbm() if model_factory is None else model_factory

    if SEQ_COL not in df.columns:
        raise ValueError(f"df has no {SEQ_COL!r} column; columns are {list(df.columns)[:8]}")
    missing_targets = [t for t in TARGETS if t not in df.columns]
    if missing_targets:
        raise ValueError(f"df has no target column(s) {missing_targets}")

    X = build_matrix(df[SEQ_COL], groups=groups, ks=ks)
    X.index = df.index
    check_feature_frame(X)                 # same leak/NaN/inf gate as cross_validate
    X_arr = X.to_numpy(dtype=float)

    model_name = getattr(model_factory, "model_name", None)
    params = getattr(model_factory, "params", None)

    models: dict[str, object] = {}
    n_fit: dict[str, int] = {}
    model_dir.mkdir(parents=True, exist_ok=True)

    for cell in CELL_TYPES:
        y = df[f"log2_{cell}"].to_numpy(dtype=float)
        has_y = np.isfinite(y)             # hepa's 88 unmeasured rows drop out here
        if has_y.sum() == 0:
            raise ValueError(f"no measured rows for log2_{cell}")
        est = model_factory()
        est.fit(X_arr[has_y], y[has_y])
        models[cell] = est
        n_fit[cell] = int(has_y.sum())
        joblib.dump(est, model_path(cell, model_dir))
        if verbose:
            print(f"  {cell:7} fitted on {n_fit[cell]}/{len(df)} measured rows "
                  f"-> {model_path(cell, model_dir).name}")

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name or type(models[CELL_TYPES[0]]).__name__,
        "params": params if params is None else dict(params),
        "cells": list(CELL_TYPES),
        "n_fit_rows": n_fit,
        "n_train_rows": int(len(df)),
        "feature_groups": list(groups),
        "ks": list(ks),
        "n_features": int(X.shape[1]),
        "feature_columns": list(X.columns),
        "log2_clip": LOG2_CLIP,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    (model_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    if verbose:
        print(f"  manifest -> {(model_dir / MANIFEST_NAME)}")
    return {"models": models, "manifest": manifest}


def load_final_models(model_dir: Path | None = None) -> dict:
    """Load the saved estimators and their manifest; raise a usable error if absent."""
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    manifest_file = model_dir / MANIFEST_NAME
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"no {MANIFEST_NAME} in {model_dir} -- run `python train_final.py "
            f"--model-dir {model_dir}` first (it fits on the whole training table)."
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    models = {}
    for cell in manifest.get("cells", CELL_TYPES):
        path = model_path(cell, model_dir)
        if not path.exists():
            raise FileNotFoundError(
                f"{manifest_file} lists cell {cell!r} but {path} is missing -- retrain."
            )
        models[cell] = joblib.load(path)
    return {"models": models, "manifest": manifest}


def predict_log2(sequences: Iterable[str] | Sequence[str] | pd.Series,
                 models: dict | None = None,
                 manifest: dict | None = None,
                 model_dir: Path | None = None) -> pd.DataFrame:
    """log2 activity per cell type, as a DataFrame with the input's index/order.

    Rebuilds the features in exactly the configuration recorded in the manifest
    and refuses to predict if the resulting column order differs from the one
    the models were fitted on.
    """
    if models is None or manifest is None:
        loaded = load_final_models(model_dir)
        models, manifest = loaded["models"], loaded["manifest"]

    index = sequences.index if isinstance(sequences, pd.Series) else None
    seqs = pd.Series([str(s) for s in sequences], index=index, dtype=object)

    X = build_matrix(seqs,
                     groups=manifest.get("feature_groups", FEATURE_GROUPS_FINAL),
                     ks=manifest.get("ks", KS_FINAL))
    expected = manifest.get("feature_columns")
    if expected is not None and list(X.columns) != list(expected):
        raise ValueError(
            "feature columns do not match the ones the models were fitted on: "
            f"built {X.shape[1]}, manifest has {len(expected)}. "
            "src/features.py changed since training -- retrain with train_final.py."
        )
    X_arr = X.to_numpy(dtype=float)

    out = pd.DataFrame(index=seqs.index, dtype=float)
    for cell in manifest.get("cells", CELL_TYPES):
        out[f"log2_{cell}"] = np.asarray(models[cell].predict(X_arr), dtype=float)
    return out


def log2_to_rel(log2_values, clip: float = LOG2_CLIP) -> np.ndarray:
    """2 ** log2, guaranteed finite and strictly positive, as the leaflet requires.

    A NaN would mean a row we cannot predict at all; that is a bug upstream, so
    it raises here rather than being quietly turned into a number.
    """
    arr = np.asarray(log2_values, dtype=float)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"{n_bad} non-finite log2 prediction(s); refusing to build ratios")
    rel = np.exp2(np.clip(arr, -clip, clip))
    if not (np.isfinite(rel).all() and (rel > 0).all()):
        raise ValueError("ratios came out non-finite or non-positive after clipping")
    return rel
