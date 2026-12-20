"""Apply the trained models to a submission-format CSV. Trains nothing.

    python inference.py --input benchmark.csv --output submission.csv
    python inference.py --input benchmark.csv --output submission.csv --model-dir models/

Input: a CSV in the submission format WITHOUT predictions. Only `guid` and
`sequence` are read; any other column is ignored, and neither the order nor the
number of rows is assumed -- the benchmark is 430 sequences, but nothing here
depends on that.

Output: the full submission format, one row per input row, with columns
guid, sequence, rel_mtubes, rel_tcell, rel_hepa.

The leaflet asks for activities RELATIVE to the reference element -- ratios,
not logarithms -- finite and strictly positive, because every block is scored
on log2 of the submitted value. The models predict log2, so the last step is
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


def submission_cols(cells) -> list[str]:
    """Submission columns for the cell types a manifest actually covers.

    The main task trains all three, so this is the leaflet's column list. The
    bonus task trains ONE organiser-named cell, and there is no honest value to
    put in the other two columns -- an untrained cell would have to be filled
    with a guess, and the scorer reads every column it is given. So a specialist
    writes only its own `rel_` column. Confirm the expected bonus layout with the
    organisers; if they want all three columns, that is a question about what the
    other two should contain, not something this script can decide.
    """
    ordered = [c for c in CELL_TYPES if c in set(cells)]
    return [ID_COL, SEQ_COL] + [f"rel_{c}" for c in ordered]

#: how many offending values an error message lists before it truncates
MAX_EXAMPLES = 5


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

    covered = [c for c in CELL_TYPES if c in manifest["cells"]]
    unknown = [c for c in manifest["cells"] if c not in CELL_TYPES]
    if unknown:
        raise ValueError(
            f"manifest names cell type(s) {unknown} that are not in {list(CELL_TYPES)}"
        )
    if not covered:
        raise ValueError(
            f"manifest covers no known cell type; it lists {sorted(manifest['cells'])} "
            f"and the known types are {list(CELL_TYPES)}"
        )

    models = {}
    for cell in covered:
        path = model_dir / manifest["cells"][cell]["model_file"]
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is named in {MANIFEST_NAME} but does not exist -- "
                "re-run train_final.py to rebuild the model directory."
            )
        models[cell] = joblib.load(path)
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

def predict_rel(X: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Predict log2 activity per cell type and convert to the submitted ratios.

    rel = 2 ** log2. The transform is monotone, so it changes nothing the
    leaflet's rank-based blocks measure; it is what block 3 and the "ratios, not
    logarithms" rule require.
    """
    values = X.to_numpy(dtype=float)
    out = pd.DataFrame(index=X.index)
    for cell in [c for c in CELL_TYPES if c in models]:
        log2 = np.asarray(models[cell].predict(values), dtype=float)
        out[f"rel_{cell}"] = np.exp2(log2)
    return out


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
        model_dir: Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """Read, predict, validate, write. Returns the submission frame."""
    manifest = load_manifest(model_dir)
    models = load_models(manifest, model_dir)

    frame = read_input(input_csv)
    if verbose:
        print(f"input: {len(frame)} row(s) from {input_csv}")

    X = build_matrix(frame[SEQ_COL], manifest)
    if verbose:
        print(f"features: {X.shape[0]} x {X.shape[1]}  "
              f"(groups={manifest['feature_config']['groups']}, "
              f"ks={manifest['feature_config']['ks']})")

    rel = predict_rel(X, models)
    validate_predictions(rel)

    cols = submission_cols(models)
    submission = frame.join(rel).reset_index()[cols]

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_csv, index=False)

    if verbose:
        print(f"wrote {output_csv} ({len(submission)} rows)")
        rel_cols = [c for c in cols if c.startswith("rel_")]
        if len(rel_cols) < len(CELL_TYPES):
            trained = ", ".join(sorted(models))
            print(f"specialist submission: {trained} only "
                  f"({len(CELL_TYPES) - len(rel_cols)} cell type(s) not trained, "
                  "their columns are not written)")
        print(submission[rel_cols].describe().loc[["min", "50%", "max"]].to_string())
    return submission


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True,
                    help="submission-format CSV without predictions (guid, sequence)")
    ap.add_argument("--output", type=Path, required=True,
                    help="where to write the full submission CSV")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                    help="directory holding manifest.json and the weights (default: models/)")
    a = ap.parse_args(argv)

    run(a.input, a.output, model_dir=a.model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
