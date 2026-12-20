"""Bonus task: predict with a specialist trained on ONE organiser-named cell type.

    python train_final.py --cells hepa --model-dir models_hepa/
    python inference_bonus.py --input benchmark.csv --output hepa.csv \\
        --model-dir models_hepa/ --require-specialist

This is deliberately a separate entry point. inference.py carries the main
submission -- the per-cell/pooled ensemble, the shared cross-cell component and
the --separate-only fallback -- and a specialist has none of those by
construction: both extra components describe relations BETWEEN cell types, and
there is only one here. Folding the two paths into one script would mean the
main submission's code reading "if specialist" at every step, which is how a
fallback quietly becomes the default.

Everything that is not about the number of cell types is imported from
inference.py rather than copied, so the input validation, the feature-column
check against the manifest and the finite/positive check on the output are
literally the same code the main submission uses.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from inference import (
    MANIFEST_NAME,
    MODEL_DIR,
    SUBMISSION_COLS,
    build_matrix,
    load_manifest,
    read_input,
    validate_predictions,
)
from src.config import CELL_TYPES, ID_COL, SEQ_COL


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


def load_specialist_models(manifest: dict, model_dir: Path | None = None,
                          require_specialist: bool = False) -> dict:
    """Load whichever per-cell models the manifest covers, one or more.

    Unlike inference.load_models this does NOT insist on all three: covering a
    subset is the whole point of the bonus task. It still refuses a manifest
    naming a cell type the project does not know, because that is a typo or a
    mismatched model directory, not a specialist.
    """
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR

    unknown = [c for c in manifest["cells"] if c not in CELL_TYPES]
    if unknown:
        raise ValueError(
            f"manifest names cell type(s) {unknown} that are not in {list(CELL_TYPES)}"
        )
    covered = [c for c in CELL_TYPES if c in manifest["cells"]]
    if not covered:
        raise ValueError(
            f"manifest covers no known cell type; it lists {sorted(manifest['cells'])} "
            f"and the known types are {list(CELL_TYPES)}"
        )
    if require_specialist and len(covered) == len(CELL_TYPES):
        raise ValueError(
            f"--require-specialist was given but {model_dir} holds the full "
            f"{len(CELL_TYPES)}-cell model, so this would write a complete "
            "submission from the bonus script. Train a specialist with "
            "`train_final.py --cells <cell> --model-dir <dir>`, or drop the flag "
            "to predict all three columns deliberately."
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


def predict_rel(X: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Predict log2 for each covered cell type and convert to submitted ratios.

    No ensemble and no shared component: a specialist is exactly its per-cell
    model, which is why its numbers reproduce the main pipeline's
    --separate-only output for that cell.
    """
    values = X.to_numpy(dtype=float)
    out = pd.DataFrame(index=X.index)
    for cell in [c for c in CELL_TYPES if c in models]:
        log2 = np.asarray(models[cell].predict(values), dtype=float)
        out[f"rel_{cell}"] = np.exp2(log2)
    return out


def run(input_csv: Path, output_csv: Path,
        model_dir: Path | None = None, require_specialist: bool = False,
        verbose: bool = True) -> pd.DataFrame:
    """Read, predict, validate, write the specialist submission."""
    manifest = load_manifest(model_dir)
    models = load_specialist_models(manifest, model_dir,
                                    require_specialist=require_specialist)

    frame = read_input(input_csv)
    if verbose:
        print(f"input: {len(frame)} row(s) from {input_csv}")

    X = build_matrix(frame[SEQ_COL], manifest)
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
                    help="where to write the specialist submission CSV")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                    help="directory holding the specialist's manifest.json and weights")
    ap.add_argument("--require-specialist", action="store_true",
                    help="refuse a model directory that covers all three cell "
                         "types; guards against pointing this script at models/ "
                         "and silently writing a full submission")
    a = ap.parse_args(argv)

    run(a.input, a.output, model_dir=a.model_dir,
        require_specialist=a.require_specialist)
    return 0


if __name__ == "__main__":
    sys.exit(main())
