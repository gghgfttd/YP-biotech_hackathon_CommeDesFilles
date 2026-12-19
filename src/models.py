"""Model factories and the experiment runner.

A "model factory" is a zero-argument callable returning a FRESH unfitted
estimator; cross_validate calls it once per (fold, target) so no state can leak
between folds. Factories built here carry a `.params` dict and a `.model_name`
so run_experiment can record exactly what was run without re-deriving it.

Nothing here calibrates or rescales predictions. Blocks 1, 2 and 4 of the
leaflet are rank based, so any monotone transform leaves them unchanged, and
block 3 is far out of reach at present -- rescaling would only add a knob that
cannot move the score.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CELL_TYPES, DATA_DIR, RANDOM_STATE, TARGETS
from src.cv import cross_validate
from src.metrics import MAX_SCORE, score, score_by_family

EXPERIMENTS_CSV = DATA_DIR / "processed" / "experiments.csv"

GBM_DEFAULTS: dict = {
    "max_iter": 300,
    "learning_rate": 0.06,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "random_state": RANDOM_STATE,
    "early_stopping": False,
}

RIDGE_DEFAULTS: dict = {"alpha": 10.0}


def make_gbm(**overrides):
    """Factory for HistGradientBoostingRegressor with the project defaults.

    Any default can be overridden:  make_gbm(max_iter=100, learning_rate=0.1)
    """
    params = {**GBM_DEFAULTS, **overrides}

    def factory():
        return HistGradientBoostingRegressor(**params)

    factory.params = params
    factory.model_name = "HistGradientBoostingRegressor"
    return factory


def make_ridge(**overrides):
    """Factory for StandardScaler -> Ridge.

    Scaling belongs INSIDE the pipeline so it is refitted on each training fold;
    scaling once outside cross_validate would leak the validation fold's mean
    and variance into training.
    """
    params = {**RIDGE_DEFAULTS, **overrides}

    def factory():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(**params)),
        ])

    factory.params = params
    factory.model_name = "StandardScaler+Ridge"
    return factory


def _factory_description(model_factory) -> tuple[str, dict]:
    """(model name, parameter dict) for a factory, falling back gracefully."""
    name = getattr(model_factory, "model_name", None)
    params = getattr(model_factory, "params", None)
    if name is not None and params is not None:
        return name, dict(params)

    try:
        est = model_factory()
    except Exception:
        return getattr(model_factory, "__name__", repr(model_factory)), {}

    name = name or type(est).__name__
    if params is None:
        try:
            params = est.get_params(deep=False)
        except AttributeError:
            params = {k: v for k, v in vars(est).items() if not k.endswith("_")}
    return name, dict(params)


def _pad_to_all_targets(oof: pd.DataFrame) -> pd.DataFrame:
    """Add the missing target columns as all-NaN.

    score() walks all three cell types. A cell with no prediction is masked out
    entirely (n_scored = 0) and contributes 0 to every block, which is the
    honest reading of "this model was never fitted for that cell type".
    """
    return oof.reindex(columns=list(TARGETS))


def run_experiment(name: str, model_factory, features_df: pd.DataFrame,
                   df: pd.DataFrame, targets=None,
                   experiments_csv: Path | None = None,
                   target_family: str = "Picornaviridae",
                   verbose: bool = True) -> dict:
    """Cross-validate, score, record one row in experiments.csv, return the result.

    `targets` defaults to all three. When fewer are given the remaining cell
    types score 0 and `partial` is True in the result: the total is then only
    the share of the 75 points those cell types can reach, NOT a comparable
    leaderboard number.

    The CSV is APPENDED to, never overwritten, so experiments accumulate.
    """
    targets = list(targets) if targets is not None else list(TARGETS)
    experiments_csv = Path(experiments_csv) if experiments_csv is not None else EXPERIMENTS_CSV

    model_name, params = _factory_description(model_factory)
    if verbose:
        print(f"[{name}] {model_name}  targets={targets}  features={features_df.shape[1]}")

    t0 = time.perf_counter()
    oof = cross_validate(model_factory, features_df, df, targets=targets, verbose=verbose)
    seconds = time.perf_counter() - t0

    oof_full = _pad_to_all_targets(oof)
    y_true = df[list(TARGETS)]

    res = score(y_true, oof_full)
    fam = score_by_family(y_true, oof_full, df["family"], target_family=target_family)

    partial = set(targets) != set(TARGETS)
    reachable = sum(
        7.0 + 6.0 + 5.0 for t in targets
    ) + (0.0 if partial else 21.0)   # block 4 needs at least two cell types

    out = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "params": json.dumps(params, default=str, sort_keys=True),
        "targets": ",".join(targets),
        "n_targets": len(targets),
        "partial": partial,
        "n_features": int(features_df.shape[1]),
        "n_rows": int(len(df)),
        "seconds": round(seconds, 1),
        "block1": res["block1_accuracy"],
        "block2": res["block2_rank"],
        "block3": res["block3_magnitude"],
        "block4": res["block4_discrimination"],
        "total": res["total"],
        "max_total": MAX_SCORE,
        "reachable_total": reachable,
    }

    for cell in CELL_TYPES:
        d = res["per_cell"][cell]
        out[f"{cell}_n"] = d["n_scored"]
        out[f"{cell}_n_active"] = d.get("n_active", 0)
        out[f"{cell}_auprc"] = d.get("auprc", np.nan)
        out[f"{cell}_spearman"] = d.get("spearman", np.nan)
        out[f"{cell}_rmse"] = d.get("rmse", np.nan)
        out[f"{cell}_b1"] = d["block1"]
        out[f"{cell}_b2"] = d["block2"]
        out[f"{cell}_b3"] = d["block3"]

    out["block4_rho_bar"] = res["block4_rho_bar"]
    for pair, rho in res["block4_pairs"].items():
        out[f"b4_{pair.replace('-', '_')}"] = rho

    for key, label in ((target_family, "picorna"), ("other", "other")):
        out[f"{label}_n"] = fam["n"][key]
        out[f"{label}_total"] = fam[key]["total"]
        out[f"{label}_b1"] = fam[key]["block1_accuracy"]
        out[f"{label}_b2"] = fam[key]["block2_rank"]

    out["_score"] = res            # full nested results, not written to CSV
    out["_score_by_family"] = fam
    out["_oof"] = oof_full

    _append_row(out, experiments_csv, verbose=verbose)
    return out


def _append_row(result: dict, path: Path, verbose: bool = True) -> None:
    """Append one flat row to experiments.csv, keeping any existing rows."""
    row = {k: v for k, v in result.items() if not k.startswith("_")}
    frame = pd.DataFrame([row])

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        frame = pd.concat([existing, frame], ignore_index=True)   # append, never overwrite
    frame.to_csv(path, index=False)
    if verbose:
        print(f"  -> appended to {path} ({len(frame)} experiment(s) recorded)")


def experiments_table(experiments_csv: Path | None = None,
                      columns=None) -> pd.DataFrame:
    """Read back the recorded experiments, newest last."""
    path = Path(experiments_csv) if experiments_csv is not None else EXPERIMENTS_CSV
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    if columns is not None:
        table = table[[c for c in columns if c in table.columns]]
    return table
