"""Apply the trained models to a submission-format CSV. Trains nothing.

    python inference.py --input benchmark.csv --output submission.csv
    python inference.py --input benchmark.csv --output submission.csv --model-dir models/
    python inference.py --input b.csv --output s.csv --separate-only
        # per-cell models alone: no ensemble, no shared component, no calibration

Input: a CSV in the submission format WITHOUT predictions. Only `guid` and
`sequence` are read; any other column is ignored, and neither the order nor the
number of rows is assumed -- the benchmark is 430 sequences, but nothing here
depends on that.

Output: the full submission format, one row per input row, with columns
guid, sequence, rel_mtubes, rel_tcell, rel_hepa.

The leaflet asks for activities RELATIVE to the reference element -- ratios,
not logarithms -- finite and strictly positive, because every block is scored
on log2 of the submitted value. Two components predict log2 and are averaged on log2 -- alpha * per-cell model
+ (1 - alpha) * pooled multi-task model, alpha = 0.5 -- and a shared cross-cell
component, built from three heads trained on actives only, is then added
IDENTICALLY to all three cell types, which leaves every difference y_c - y_c'
untouched and block 4 of the leaflet invariant. Last before the ratio comes a
shared-slope calibration, y_c -> a_c + s*y_c with one positive s for all three
cell types: that is the largest family of transforms that moves block 3 while
leaving blocks 1, 2 and 4 bit for bit identical. The ratio is formed last. --separate-only falls back to the per-cell models alone. The last step is
rel = 2 ** log2, and the result is checked before anything is written: a NaN, an
infinity or a non-positive ratio stops the run instead of producing a file the
scorer would reject.

Feature building is pinned by models/manifest.json: the same groups, the same
k, and the same column order the models were fitted on. If the matrix built here
does not reproduce that column list position for position, the run fails with a
message naming the difference rather than feeding sklearn a silently permuted
matrix, which would predict nonsense without raising anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib        # ships with scikit-learn; not an extra dependency
import numpy as np
import pandas as pd

from src.config import CELL_TYPES, ID_COL, PROJECT_ROOT, SEQ_COL
from src.features import build_features

MODEL_DIR = PROJECT_ROOT / "models"
MANIFEST_NAME = "manifest.json"

#: the submission's column order, from the leaflet
SUBMISSION_COLS = [ID_COL, SEQ_COL] + [f"rel_{c}" for c in CELL_TYPES]

#: how many offending values an error message lists before it truncates
MAX_EXAMPLES = 5


class BlankTemplateError(ValueError):
    """The input has rows but not a single guid -- the blank submission template.

    Kept separate from the other input errors so main() can answer it with one
    plain sentence instead of a traceback: it is the one failure a first-time
    user hits by pointing --input at data/results/submission_template.csv, which
    ships empty.
    """


def _examples(values, n: int = MAX_EXAMPLES) -> str:
    vals = list(values)
    shown = ", ".join(repr(v) for v in vals[:n])
    more = "" if len(vals) <= n else f", ... (+{len(vals) - n} more)"
    return f"[{shown}{more}]"


# --- loading -----------------------------------------------------------------

def load_manifest(model_dir: Path | None = None) -> dict:
    """Read models/manifest.json, failing with a usable message if it is absent."""
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    path = model_dir / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python train_final.py` first, or point "
            f"--model-dir at a directory holding {MANIFEST_NAME} and the weights."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    for key in ("feature_config", "feature_columns", "cells"):
        if key not in manifest:
            raise ValueError(f"{path} has no {key!r} key; it was not written by train_final.py")
    return manifest


def load_models(manifest: dict, model_dir: Path | None = None) -> dict:
    """Load one fitted model per cell type, as named by the manifest."""
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR

    missing = [c for c in CELL_TYPES if c not in manifest["cells"]]
    if missing:
        raise ValueError(
            f"manifest covers {sorted(manifest['cells'])} but the main submission "
            f"needs all of {CELL_TYPES}; missing: {missing}. A model directory "
            "holding fewer cell types is a bonus-task specialist -- predict with "
            "inference_bonus.py instead."
        )

    models = {"separate": {}, "pooled": None, "heads": None}
    for cell in CELL_TYPES:
        path = model_dir / manifest["cells"][cell]["model_file"]
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is named in {MANIFEST_NAME} but does not exist -- "
                "re-run train_final.py to rebuild the model directory."
            )
        models["separate"][cell] = joblib.load(path)

    ens = manifest.get("ensemble")
    if ens:
        path = model_dir / ens["pooled_model_file"]
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is named as the ensemble's pooled model in {MANIFEST_NAME} "
                "but does not exist -- re-run train_final.py, or pass "
                "--separate-only to predict from the per-cell models alone."
            )
        models["pooled"] = joblib.load(path)

    head = manifest.get("common_head")
    if head:
        models["heads"] = {}
        for cell, fname in head["head_files"].items():
            path = model_dir / fname
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is named as a common head in {MANIFEST_NAME} but does "
                    "not exist -- re-run train_final.py, or pass --separate-only "
                    "to predict from the per-cell models alone."
                )
            models["heads"][cell] = joblib.load(path)
    return models


# --- input -------------------------------------------------------------------

def read_input(path: Path) -> pd.DataFrame:
    """Read the submission-format input and keep only guid and sequence.

    Rejects: missing columns, missing/duplicated guids, missing or blank
    sequences. Row order and row count are not relied on anywhere.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"input CSV not found: {path}")

    frame = pd.read_csv(path, dtype={ID_COL: str, SEQ_COL: str})

    missing_cols = [c for c in (ID_COL, SEQ_COL) if c not in frame.columns]
    if missing_cols:
        raise ValueError(
            f"{path} is missing required column(s) {missing_cols}; "
            f"found {list(frame.columns)}. The submission format is "
            f"{','.join(SUBMISSION_COLS)}."
        )

    frame = frame[[ID_COL, SEQ_COL]].copy()

    if len(frame) == 0:
        raise ValueError(f"{path} has no data rows")

    bad_guid = frame[ID_COL].isna()
    if bad_guid.all():
        raise BlankTemplateError(
            f"{path} is blank: {len(frame)} row(s) and not one {ID_COL}. This is "
            f"the empty submission template -- point --input at the benchmark CSV "
            f"with {ID_COL} and {SEQ_COL} filled in."
        )
    if bad_guid.any():
        raise ValueError(f"{path}: {int(bad_guid.sum())} row(s) have a missing {ID_COL}")

    dup = frame[ID_COL][frame[ID_COL].duplicated()].unique()
    if len(dup):
        raise ValueError(
            f"{path}: {len(dup)} duplicated {ID_COL}(s): {_examples(dup)}. "
            "Every table in this project is keyed by guid, so a duplicate would "
            "make the output ambiguous."
        )

    missing_seq = frame[SEQ_COL].isna()
    if missing_seq.any():
        guids = frame.loc[missing_seq, ID_COL]
        raise ValueError(
            f"{path}: {int(missing_seq.sum())} row(s) have a missing {SEQ_COL}, "
            f"e.g. guid {_examples(guids)}"
        )

    blank = frame[SEQ_COL].str.strip().str.len() == 0
    if blank.any():
        guids = frame.loc[blank, ID_COL]
        raise ValueError(
            f"{path}: {int(blank.sum())} row(s) have an empty {SEQ_COL}, "
            f"e.g. guid {_examples(guids)}. An empty sequence yields an all-zero "
            "feature row, which would quietly get a prediction rather than fail."
        )

    return frame.set_index(ID_COL)


# --- features ----------------------------------------------------------------

def build_matrix(sequences: pd.Series, manifest: dict) -> pd.DataFrame:
    """Build the feature matrix exactly as the manifest pins it, or raise.

    The column list is compared position for position. sklearn estimators index
    columns by position and would happily predict from a permuted matrix, so a
    mismatch has to be an error here, not a warning.
    """
    cfg = manifest["feature_config"]
    X = build_features(sequences, groups=list(cfg["groups"]), ks=tuple(cfg["ks"]))

    expected = list(manifest["feature_columns"])
    got = list(X.columns)
    if got != expected:
        raise ValueError(_describe_column_mismatch(expected, got, cfg))

    non_finite = ~np.isfinite(X.to_numpy(dtype=float))
    if non_finite.any():
        cols = X.columns[non_finite.any(axis=0)]
        raise ValueError(
            f"feature matrix has {int(non_finite.sum())} non-finite value(s) in "
            f"{len(cols)} column(s): {_examples(cols)}"
        )
    return X


def _describe_column_mismatch(expected: list[str], got: list[str], cfg: dict) -> str:
    """Say precisely how the built matrix differs from the manifest."""
    parts = [
        "feature columns do not match models/manifest.json: the models were "
        f"fitted on {len(expected)} column(s), this run built {len(got)}"
    ]
    missing = [c for c in expected if c not in set(got)]
    extra = [c for c in got if c not in set(expected)]
    if missing:
        parts.append(f"{len(missing)} manifest column(s) absent here: {_examples(missing)}")
    if extra:
        parts.append(f"{len(extra)} column(s) built here but unknown to the manifest: "
                     f"{_examples(extra)}")
    if not missing and not extra:
        first = next(i for i, (a, b) in enumerate(zip(expected, got)) if a != b)
        parts.append(
            f"same column set in a different ORDER, first difference at position "
            f"{first}: manifest has {expected[first]!r}, this run built {got[first]!r}"
        )
    parts.append(
        f"the manifest was built with groups={cfg['groups']} ks={cfg['ks']}; "
        "src/features.py has probably changed since training -- re-run train_final.py"
    )
    return "; ".join(parts)


# --- prediction --------------------------------------------------------------

def _pooled_matrix(X: pd.DataFrame, cell: str, manifest: dict) -> np.ndarray:
    """The wide features plus the one-hot cell columns, in the trained order."""
    ens = manifest["ensemble"]
    cell_cols = list(ens["cell_columns"])
    block = X.copy()
    for col in cell_cols:
        block[col] = 1.0 if col == f"cell_{cell}" else 0.0

    expected = list(ens["pooled_feature_columns"])
    got = list(block.columns)
    if got != expected:
        raise ValueError(
            "pooled feature columns do not match models/manifest.json: the pooled "
            f"model was fitted on {len(expected)} column(s), this run built "
            f"{len(got)}. Re-run train_final.py."
        )
    return block.to_numpy(dtype=float)


def _check_head_columns(X: pd.DataFrame, head: dict) -> None:
    """The heads take the same wide matrix; verify it POSITIONALLY, as elsewhere."""
    expected = list(head["feature_columns"])
    got = list(X.columns)
    if got != expected:
        raise ValueError(
            "common-head feature columns do not match models/manifest.json: the "
            f"heads were fitted on {len(expected)} column(s), this run built "
            f"{len(got)}. Re-run train_final.py."
        )


def common_component(X: pd.DataFrame, models: dict, manifest: dict) -> pd.Series:
    """w * mean(sd) * mean_c[(m_c - mean_c) / sd_c] -- ONE value per sequence.

    The same number is added to all three cell types, so every pairwise
    difference y_c - y_c' is left exactly as the base ensemble produced it and
    block 4 of the leaflet cannot move. Block 1 can, slightly: it ranks within a
    cell, and this term shifts each sequence by its own amount.

    The standardising mean and sd come from the manifest, never from the input
    file: computing them per batch would make one sequence's prediction depend
    on which others were submitted alongside it.
    """
    head = manifest["common_head"]
    _check_head_columns(X, head)

    values = X.to_numpy(dtype=float)
    z = []
    for cell in CELL_TYPES:
        stats = head["stats"][cell]
        sd = float(stats["sd"])
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(
                f"common head for {cell} has a non-positive sd ({sd}) in "
                f"{MANIFEST_NAME}; re-run train_final.py."
            )
        m = np.asarray(models["heads"][cell].predict(values), dtype=float)
        z.append((m - float(stats["mean"])) / sd)

    common = np.mean(np.vstack(z), axis=0)
    return pd.Series(float(head["w"]) * float(head["mean_sd"]) * common,
                     index=X.index, dtype=float)


def apply_calibration(log2: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """y_c -> a_c + s * y_c, one shared slope s > 0 and a per-cell offset.

    Applied AFTER the ensemble and the shared component and BEFORE the ratio,
    because it was fitted on log2 and that is the scale block 3 is scored on.

    Blocks 1 and 2 rank within a cell, and a positive affine map is increasing,
    so their ranking is untouched. Block 4 ranks y_c - y_c', which maps to
    s*(y_c - y_c') + (a_c - a_c') -- again positive affine, again the same
    ranking. Only block 3, which reads absolute magnitude, can move.
    """
    cal = manifest["calibration"]
    slope = float(cal["slope"])
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError(
            f"calibration slope in {MANIFEST_NAME} is {slope}, which is not "
            "positive; a non-positive slope would reverse the ranking. Re-run "
            "train_final.py, or pass --separate-only."
        )

    out = log2.copy()
    for cell in CELL_TYPES:
        offset = float(cal["offsets"][cell])
        if not np.isfinite(offset):
            raise ValueError(f"calibration offset for {cell} is {offset}")
        out[f"log2_{cell}"] = offset + slope * log2[f"log2_{cell}"]
    return out


def predict_log2(X: pd.DataFrame, models: dict, manifest: dict,
                 use_ensemble: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Predict log2 activity per cell type, averaging the two components.

        final = alpha * per-cell model + (1 - alpha) * pooled model

    The two are averaged HERE, on log2, before the ratio is formed. Averaging
    after exponentiating would be a different (geometric vs arithmetic) mean and
    would not be the combination that was measured in 06_pooled.ipynb.

    With use_ensemble=False, or a manifest holding no pooled model, only the
    per-cell models are used -- the original behaviour, unchanged.
    """
    values = X.to_numpy(dtype=float)
    ens = manifest.get("ensemble")
    blend = bool(ens) and models.get("pooled") is not None and use_ensemble
    alpha = float(ens["alpha"]) if blend else 1.0

    if verbose:
        if blend:
            print(f"ensemble: alpha = {alpha} "
                  f"(per-cell {alpha:.2f} / pooled {1 - alpha:.2f})")
        elif ens and not use_ensemble:
            print("per-cell models only (--separate-only); the pooled model is "
                  "present but not used")
        else:
            print("per-cell models only (no pooled model in the manifest)")

    out = pd.DataFrame(index=X.index, dtype=float)
    for cell in CELL_TYPES:
        log2 = np.asarray(models["separate"][cell].predict(values), dtype=float)
        if blend:
            pooled = np.asarray(
                models["pooled"].predict(_pooled_matrix(X, cell, manifest)), dtype=float
            )
            log2 = alpha * log2 + (1.0 - alpha) * pooled
        out[f"log2_{cell}"] = log2

    head = manifest.get("common_head")
    if head and models.get("heads") and use_ensemble and float(head["w"]) > 0:
        shift = common_component(X, models, manifest)
        for cell in CELL_TYPES:                    # IDENTICAL shift for every cell
            out[f"log2_{cell}"] = out[f"log2_{cell}"] + shift
        if verbose:
            print(f"common component: w = {head['w']} "
                  f"(statistics from {head['stats_source']}), "
                  f"shift in [{shift.min():+.3f}, {shift.max():+.3f}]")
    elif verbose and head and not use_ensemble:
        print("common component skipped (--separate-only)")

    cal = manifest.get("calibration")
    if cal and use_ensemble:
        out = apply_calibration(out, manifest)
        if verbose:
            print(f"calibration: s = {cal['slope']:.4f}, offsets "
                  f"{ {c: round(float(cal['offsets'][c]), 3) for c in CELL_TYPES} }")
    elif verbose and cal and not use_ensemble:
        print("calibration skipped (--separate-only)")

    if not np.isfinite(out.to_numpy(dtype=float)).all():
        bad = int((~np.isfinite(out.to_numpy(dtype=float))).sum())
        raise ValueError(
            f"{bad} non-finite log2 prediction(s) before conversion to ratios; "
            "nothing was written."
        )
    return out


def to_rel(log2: pd.DataFrame) -> pd.DataFrame:
    """rel = 2 ** log2.

    Monotone, so it changes nothing the leaflet's rank-based blocks measure; it
    is what block 3 and the "ratios, not logarithms" rule require.
    """
    out = pd.DataFrame(index=log2.index)
    for cell in CELL_TYPES:
        out[f"rel_{cell}"] = np.exp2(log2[f"log2_{cell}"].to_numpy(dtype=float))
    return out


def predict_rel(X: pd.DataFrame, models: dict, manifest: dict | None = None,
                use_ensemble: bool = True, verbose: bool = False) -> pd.DataFrame:
    """log2 prediction (ensembled when available) converted to submitted ratios."""
    manifest = manifest if manifest is not None else {}
    return to_rel(predict_log2(X, models, manifest, use_ensemble, verbose))


def validate_predictions(rel: pd.DataFrame) -> None:
    """Enforce the leaflet's rule: every ratio finite and strictly positive."""
    for col in rel.columns:
        values = rel[col].to_numpy(dtype=float)

        nan = np.isnan(values)
        if nan.any():
            raise ValueError(
                f"{col}: {int(nan.sum())} NaN prediction(s), e.g. guid "
                f"{_examples(rel.index[nan])}"
            )
        inf = np.isinf(values)
        if inf.any():
            raise ValueError(
                f"{col}: {int(inf.sum())} infinite prediction(s), e.g. guid "
                f"{_examples(rel.index[inf])}. The submission must be finite "
                "because every block is scored on log2 of it."
            )
        non_positive = values <= 0.0
        if non_positive.any():
            raise ValueError(
                f"{col}: {int(non_positive.sum())} prediction(s) are zero or "
                f"negative, e.g. guid {_examples(rel.index[non_positive])}. "
                "The submission must be strictly positive: log2 of it is undefined."
            )


# --- the run -----------------------------------------------------------------

def run(input_csv: Path, output_csv: Path,
        model_dir: Path | None = None, use_ensemble: bool = True,
        verbose: bool = True) -> pd.DataFrame:
    """Read, predict, validate, write. Returns the submission frame."""
    # the input is checked BEFORE the weights are loaded: a blank template or a
    # malformed CSV should fail in a second, not after unpickling every model
    frame = read_input(input_csv)
    if verbose:
        print(f"input: {len(frame)} row(s) from {input_csv}")

    manifest = load_manifest(model_dir)
    models = load_models(manifest, model_dir)

    X = build_matrix(frame[SEQ_COL], manifest)
    if verbose:
        print(f"features: {X.shape[0]} x {X.shape[1]}  "
              f"(groups={manifest['feature_config']['groups']}, "
              f"ks={manifest['feature_config']['ks']})")

    rel = predict_rel(X, models, manifest, use_ensemble=use_ensemble,
                      verbose=verbose)
    validate_predictions(rel)

    submission = frame.join(rel).reset_index()[SUBMISSION_COLS]

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_csv, index=False)

    if verbose:
        print(f"wrote {output_csv} ({len(submission)} rows)")
        desc = submission[[f"rel_{c}" for c in CELL_TYPES]].describe().loc[
            ["min", "50%", "max"]
        ]
        print(desc.to_string())
    return submission


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True,
                    help="submission-format CSV without predictions (guid, sequence)")
    ap.add_argument("--output", type=Path, required=True,
                    help="where to write the full submission CSV")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                    help="directory holding manifest.json and the weights (default: models/)")
    ap.add_argument("--separate-only", action="store_true",
                    help="ignore the pooled model, the common heads and the "
                         "calibration, and predict from the three per-cell models "
                         "alone (the pre-ensemble behaviour)")
    a = ap.parse_args(argv)

    try:
        run(a.input, a.output, model_dir=a.model_dir,
            use_ensemble=not a.separate_only)
    except BlankTemplateError as exc:
        # the one input error that is a mistake rather than a bug: answer it with
        # a sentence, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
