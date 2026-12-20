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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ACTIVITY_THRESHOLD, CELL_TYPES, DATA_DIR, RANDOM_STATE, TARGETS
from src.cv import cross_validate, make_folds
from src.metrics import MAX_SCORE, PAIRS, W_BLOCK4_TOTAL, score, score_by_family

EXPERIMENTS_CSV = DATA_DIR / "processed" / "experiments.csv"
OOF_DIR = DATA_DIR / "processed" / "oof"

BLOCK123_PER_CELL = 7.0 + 6.0 + 5.0   # 18 points per cell type from blocks 1-3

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


class ActivityProbability:
    """HistGradientBoostingClassifier wrapped to look like a regressor to cross_validate.

    The project's tables hold log2 activities, and the leaflet defines "active"
    as log2 > 0 on the MEASURED value. This wrapper binarises the target itself,
    so the same `df` and the same cross_validate call serve both the regressor
    and the classifier, on exactly the same folds.

    `predict` returns P(active) rather than a hard 0/1 label: the gated
    construction needs a continuous score, and a hard label would throw away the
    ordering that blocks 1 and 4 are scored on.

    Probabilities are deliberately NOT calibrated. Blocks 1, 2 and 4 are rank
    based, so any monotone recalibration leaves them unchanged; it would only
    matter through the gate term, and tuning lambda already covers that.
    """

    def __init__(self, threshold: float = ACTIVITY_THRESHOLD, **params):
        self.threshold = float(threshold)
        self.params = dict(params)
        self.clf = HistGradientBoostingClassifier(**params)

    def fit(self, X, y, sample_weight=None):
        labels = np.asarray(y, dtype=float) > self.threshold
        seen = np.unique(labels)
        if len(seen) < 2:
            # a fold with one class only: predict that class's probability flat,
            # rather than letting sklearn raise deep inside the fit
            self.constant_ = float(seen[0])
            return self
        self.constant_ = None
        if sample_weight is None:
            self.clf.fit(X, labels)
        else:
            self.clf.fit(X, labels, sample_weight=sample_weight)
        return self

    def predict(self, X):
        """P(active), as a float array."""
        if self.constant_ is not None:
            return np.full(len(X), self.constant_, dtype=float)
        return self.clf.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


def make_gbm_classifier(**overrides):
    """Factory for the activity classifier, on the SAME parameters as make_gbm.

    Keeping the hyper-parameters identical to the regressor's is what makes the
    comparison in 05_gated.ipynb honest: any difference between the two halves
    comes from the task, not from one of them being tuned harder.
    """
    params = {**GBM_DEFAULTS, **overrides}
    threshold = params.pop("threshold", ACTIVITY_THRESHOLD)

    def factory():
        return ActivityProbability(threshold=threshold, **params)

    factory.params = {**params, "threshold": threshold}
    factory.model_name = "HistGradientBoostingClassifier->P(active)"
    return factory


def active_weights(df: pd.DataFrame, w: float, targets=None,
                   threshold: float = 0.0) -> dict:
    """Per-target training weights: `w` for the true actives, 1.0 for the rest.

    "Active" is the leaflet's own definition, the one blocks 2 and 3 use and the
    one 03_actives.ipynb measured on: log2 activity strictly above `threshold`,
    read from the MEASURED value, never from a prediction. It is computed per
    cell type, so a sequence can be weighted up for hepa and not for mtubes.

    Rows whose target is NaN get 1.0 as a placeholder; cross_validate drops them
    from the fit anyway, so the value is never used.

    Returns {target: Series indexed by guid}, which cross_validate aligns by guid.
    """
    if w <= 0:
        raise ValueError(f"w must be positive, got {w}")
    targets = list(targets) if targets is not None else list(TARGETS)

    out = {}
    for target in targets:
        y = df[target]
        is_active = (y > threshold).fillna(False)
        out[target] = pd.Series(
            np.where(is_active, float(w), 1.0), index=df.index, name=target, dtype=float
        )
    return out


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


def reachable_total(targets) -> float:
    """Highest score these targets can reach, given the leaflet's block 4.

    Blocks 1-3 give 18 points per cell type. Block 4 is ONE 21-point term built
    from the mean of three pairwise Spearman correlations, and a pair whose
    other cell type was never predicted contributes 0 to that mean. So a model
    fitted on k cell types can only reach the share of block 4 that its
    complete pairs cover:

        1 cell type  -> 0 of 3 pairs ->  0.0  ->  18 points
        2 cell types -> 1 of 3 pairs ->  7.0  ->  43 points
        3 cell types -> 3 of 3 pairs -> 21.0  ->  75 points

    The earlier version gave block 4 all-or-nothing and so understated a
    two-target run as 36 instead of 43.
    """
    cells = {str(t).replace("log2_", "") for t in targets}
    complete_pairs = sum(1 for c0, c1 in PAIRS if c0 in cells and c1 in cells)
    block4 = W_BLOCK4_TOTAL * complete_pairs / len(PAIRS)
    return BLOCK123_PER_CELL * len(cells) + block4


def save_oof(oof: pd.DataFrame, name: str, seed: int,
             oof_dir: Path | None = None) -> Path:
    """Write out-of-fold predictions to data/processed/oof/{name}_seed{seed}.csv.

    Indexed by guid so the files can be joined across models for an ensemble.
    """
    oof_dir = Path(oof_dir) if oof_dir is not None else OOF_DIR
    oof_dir.mkdir(parents=True, exist_ok=True)
    path = oof_dir / f"{name}_seed{seed}.csv"
    oof.to_csv(path, index=True)       # index=guid
    return path


def run_experiment(name: str, model_factory, features_df: pd.DataFrame,
                   df: pd.DataFrame, targets=None,
                   experiments_csv: Path | None = None,
                   target_family: str = "Picornaviridae",
                   seed: int = RANDOM_STATE,
                   save_predictions: bool = True,
                   oof_dir: Path | None = None,
                   sample_weight=None,
                   extra: dict | None = None,
                   verbose: bool = True) -> dict:
    """Cross-validate, score, record one row in experiments.csv, return the result.

    `targets` defaults to all three. When fewer are given the remaining cell
    types score 0 and `partial` is True in the result: the total is then only
    the share of the 75 points those cell types can reach, NOT a comparable
    leaderboard number.

    `seed` labels the run and names the saved OOF file; it does NOT build the
    folds here -- pass a `df` whose folds already come from that seed (see
    run_repeated). Out-of-fold predictions are written to
    data/processed/oof/{name}_seed{seed}.csv unless save_predictions=False.

    `sample_weight` is handed straight to cross_validate, which applies it to
    the training slice of each fold only; see active_weights(). `extra` is a
    dict of plain values written into the CSV row (for instance {"w_active": 3}),
    so a configuration knob is recorded next to the score it produced.

    The CSV is APPENDED to, never overwritten, so experiments accumulate.
    """
    targets = list(targets) if targets is not None else list(TARGETS)

    model_name, params = _factory_description(model_factory)
    if verbose:
        print(f"[{name}] {model_name}  targets={targets}  features={features_df.shape[1]}")

    t0 = time.perf_counter()
    oof = cross_validate(model_factory, features_df, df, targets=targets,
                         sample_weight=sample_weight, verbose=verbose)
    seconds = time.perf_counter() - t0

    return record_experiment(
        name, oof, df, targets=targets, model_name=model_name, params=params,
        n_features=int(features_df.shape[1]), seconds=seconds, seed=seed,
        experiments_csv=experiments_csv, target_family=target_family,
        save_predictions=save_predictions, oof_dir=oof_dir, extra=extra,
        verbose=verbose,
    )


def record_experiment(name: str, oof: pd.DataFrame, df: pd.DataFrame,
                      targets=None, model_name: str = "", params: dict | None = None,
                      n_features: int = 0, seconds: float = float("nan"),
                      seed=RANDOM_STATE,
                      experiments_csv: Path | None = None,
                      target_family: str = "Picornaviridae",
                      save_predictions: bool = True,
                      oof_dir: Path | None = None,
                      extra: dict | None = None,
                      verbose: bool = True) -> dict:
    """Score an out-of-fold frame that already exists and append one CSV row.

    This is the half of run_experiment that does not fit anything. It exists so
    a construction built FROM saved out-of-fold predictions -- the gated
    predictor of 05_gated.ipynb sweeps lambda over frozen p and r -- can be
    scored and recorded without refitting a single model. run_experiment is now
    "cross_validate, then record_experiment", so both paths write identical rows.
    """
    targets = list(targets) if targets is not None else list(TARGETS)
    experiments_csv = Path(experiments_csv) if experiments_csv is not None else EXPERIMENTS_CSV
    params = dict(params) if params else {}

    oof_full = _pad_to_all_targets(oof)
    y_true = df[list(TARGETS)]

    res = score(y_true, oof_full)
    # `family` is analysis-only and may be absent from a non-project table;
    # its breakdown is a convenience, so a missing column must not fail the run.
    fam = (score_by_family(y_true, oof_full, df["family"], target_family=target_family)
           if "family" in df.columns else None)

    partial = set(targets) != set(TARGETS)
    reachable = reachable_total(targets)

    out = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "params": json.dumps(params, default=str, sort_keys=True),
        **(dict(extra) if extra else {}),
        "targets": ",".join(targets),
        "n_targets": len(targets),
        "partial": partial,
        "n_features": int(n_features),
        "n_rows": int(len(df)),
        "seed": seed,
        "seconds": round(float(seconds), 1),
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
        out[f"{label}_n"] = fam["n"][key] if fam else np.nan
        out[f"{label}_total"] = fam[key]["total"] if fam else np.nan
        out[f"{label}_b1"] = fam[key]["block1_accuracy"] if fam else np.nan
        out[f"{label}_b2"] = fam[key]["block2_rank"] if fam else np.nan

    if save_predictions:
        out["oof_path"] = str(save_oof(oof_full, name, seed, oof_dir))

    out["_score"] = res            # full nested results, not written to CSV
    out["_score_by_family"] = fam
    out["_oof"] = oof_full

    _append_row(out, experiments_csv, verbose=verbose)
    return out


BLOCK_COLS = ["block1", "block2", "block3", "block4", "total"]


def run_repeated(name: str, model_factory, features_df: pd.DataFrame,
                 df: pd.DataFrame, seeds=(RANDOM_STATE, 1, 2), targets=None,
                 experiments_csv: Path | None = None,
                 oof_dir: Path | None = None,
                 folds_dir: Path | None = None,
                 sample_weight=None,
                 extra: dict | None = None,
                 verbose: bool = True) -> dict:
    """Repeat the whole cross-validation under several fold seeds.

    One CV run gives a single number with no error bar, and with 1686 rows the
    fold draw moves the score by a non-trivial amount. Repeating over seeds
    turns the score into mean +- std, which is what tells a real improvement
    apart from a lucky split.

    Each seed builds its OWN folds (make_folds(df, seed=seed)) and is recorded
    in experiments.csv as a normal row carrying that seed. One extra summary
    row is appended with seed="mean", the per-block means, and std_total.

    `folds_dir` redirects where the per-seed fold files are written; leave it
    None to use the project's data/processed. It is needed whenever `df` is not
    the project's training table, since the committed folds.csv covers only
    those guids.

    `sample_weight` and `extra` are passed through to run_experiment unchanged.
    Weights depend on the measured targets, not on the fold draw, so the same
    weight vector is correct for every seed.

    Returns {"per_seed": [...], "mean": {...}, "std": {...}, "summary": DataFrame}.
    """
    seeds = list(seeds)
    targets = list(targets) if targets is not None else list(TARGETS)
    experiments_csv = Path(experiments_csv) if experiments_csv is not None else EXPERIMENTS_CSV

    if verbose:
        model_name, _ = _factory_description(model_factory)
        print(f"=== run_repeated [{name}] {model_name} over seeds {seeds} ===")

    per_seed = []
    for seed in seeds:
        folds_csv = (Path(folds_dir) / f"folds_seed{seed}.csv"
                     if folds_dir is not None else None)
        # each seed gets its own folds; folds_csv=None -> project data/processed
        df_seed = make_folds(df, folds_csv=folds_csv, seed=seed)
        res = run_experiment(
            name, model_factory, features_df, df_seed, targets=targets,
            experiments_csv=experiments_csv, seed=seed, oof_dir=oof_dir,
            sample_weight=sample_weight, extra=extra, verbose=verbose,
        )
        per_seed.append(res)
        if verbose:
            print(f"  seed {seed}: total {res['total']:6.2f} / {res['reachable_total']:.0f}")

    frame = pd.DataFrame([{**{"seed": r["seed"]},
                           **{c: r[c] for c in BLOCK_COLS}} for r in per_seed])
    mean = {c: float(frame[c].mean()) for c in BLOCK_COLS}
    # ddof=1: these seeds are a sample of possible fold draws, not the whole set
    std = {c: float(frame[c].std(ddof=1)) if len(frame) > 1 else 0.0 for c in BLOCK_COLS}

    first = per_seed[0]
    summary_row = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": first["model"],
        "params": first["params"],
        **(dict(extra) if extra else {}),
        "targets": ",".join(targets),
        "n_targets": len(targets),
        "partial": first["partial"],
        "n_features": int(features_df.shape[1]),
        "n_rows": int(len(df)),
        "seed": "mean",
        "n_seeds": len(seeds),
        "seeds": ",".join(str(x) for x in seeds),
        "seconds": round(sum(r["seconds"] for r in per_seed), 1),
        "max_total": MAX_SCORE,
        "reachable_total": first["reachable_total"],
        **{c: mean[c] for c in BLOCK_COLS},
        **{f"std_{c}": std[c] for c in BLOCK_COLS},
    }
    _append_row(summary_row, experiments_csv, verbose=verbose)

    summary = pd.DataFrame(
        {"mean": pd.Series(mean), "std": pd.Series(std)}
    ).loc[BLOCK_COLS]
    summary["reachable"] = [21.0, 18.0, 15.0, 21.0, first["reachable_total"]]

    if verbose:
        print(f"  mean total {mean['total']:.2f} +- {std['total']:.2f} "
              f"over {len(seeds)} seeds")
    return {"per_seed": per_seed, "mean": mean, "std": std,
            "summary": summary, "seeds": seeds, "frame": frame}


def format_repeated(res: dict, name: str = "") -> str:
    """mean +- std per block, as a short table."""
    lines = [f"{name}  ({len(res['seeds'])} seeds: {res['seeds']})" if name else ""]
    lines.append(f"  {'block':11} {'mean':>8} {'std':>7} {'reachable':>10}")
    labels = {"block1": "1 accuracy", "block2": "2 rank", "block3": "3 magnitude",
              "block4": "4 discrim.", "total": "TOTAL"}
    for key in BLOCK_COLS:
        row = res["summary"].loc[key]
        lines.append(f"  {labels[key]:11} {row['mean']:8.2f} {row['std']:7.2f} "
                     f"{row['reachable']:10.0f}")
    return "\n".join(l for l in lines if l)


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
