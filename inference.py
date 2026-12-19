#!/usr/bin/env python
"""Submission inference: a CSV in submission format without predictions -> the same CSV filled in.

    python inference.py --input data/results/submission_template.csv \
                        --output data/results/submission.csv
    python inference.py --input blind.csv --output out.csv --model-dir models/

The input needs the two columns `guid` and `sequence`; `rel_mtubes`, `rel_tcell`
and `rel_hepa` may be absent or empty and are (over)written. Row order and row
count are taken from the input and preserved exactly -- nothing here depends on
either, every row is predicted from its own sequence.

Output values are ACTIVITY RATIOS (rel = 2 ** predicted log2), finite and
strictly positive, as the scoring leaflet requires -- never log2 values.

The models are the ones train_final.py fitted on the whole training table; this
script never trains (pass --train-if-missing to fit them on the spot when the
model directory is empty).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # import src.* when run directly

from src.config import CELL_TYPES, ID_COL, REL_COLS, SEQ_COL, SUBMISSION_TEMPLATE  # noqa: E402
from src.final_models import (                             # noqa: E402
    DEFAULT_MODEL_DIR,
    fit_final_models,
    load_final_models,
    log2_to_rel,
    predict_log2,
)

SUBMISSION_COLS = [ID_COL, SEQ_COL] + REL_COLS
VALID_BASES = set("ACGTUNacgtun")


def read_submission_input(path: Path) -> tuple[pd.DataFrame, int]:
    """Read the submission-format CSV; return (rows to predict, n_blank_rows dropped).

    The shipped template carries empty padding rows (no guid, no sequence);
    those are dropped and reported rather than being predicted as "". A row with
    a guid but no sequence is an error -- it cannot be scored and must not be
    silently filled with a made-up number.
    """
    df = pd.read_csv(path, dtype={ID_COL: "string", SEQ_COL: "string"})
    missing = [c for c in (ID_COL, SEQ_COL) if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} has no {missing} column(s); submission format is "
            f"{','.join(SUBMISSION_COLS)}. Found: {list(df.columns)}"
        )

    guid = df[ID_COL].fillna("").str.strip()
    seq = df[SEQ_COL].fillna("").str.strip()
    blank = (guid == "") & (seq == "")
    n_blank = int(blank.sum())
    df = df.loc[~blank].copy()
    df[ID_COL], df[SEQ_COL] = guid[~blank], seq[~blank]

    bad = df[(df[SEQ_COL] == "") | (df[ID_COL] == "")]
    if len(bad):
        raise ValueError(
            f"{len(bad)} row(s) in {path} have a guid but no sequence (or the other way "
            f"round), e.g. guid={bad[ID_COL].iloc[0]!r}; cannot predict those."
        )
    dup = df[ID_COL][df[ID_COL].duplicated()].unique()
    if len(dup):
        raise ValueError(f"{path} has {len(dup)} duplicated guid(s), e.g. {list(dup[:5])}")

    odd = sorted({ch for s in df[SEQ_COL] for ch in s} - VALID_BASES)
    if odd:
        print(f"  warning: sequences contain non-ACGTUN characters {odd[:10]}; "
              "k-mer windows covering them are skipped (see src/feat_kmer.py)")
    return df.reset_index(drop=True), n_blank


def predict_submission(df: pd.DataFrame, model_dir: Path | None = None,
                       models: dict | None = None, manifest: dict | None = None,
                       verbose: bool = True) -> pd.DataFrame:
    """Return the submission frame: guid, sequence, rel_mtubes, rel_tcell, rel_hepa.

    `df` needs a `sequence` column and the guids either as a column or as its
    index -- the team's tables are indexed by guid, the submission file is not.
    """
    if ID_COL not in df.columns:
        if df.index.name != ID_COL:
            raise ValueError(
                f"df must carry a {ID_COL!r} column or be indexed by it; "
                f"index name is {df.index.name!r}, columns are {list(df.columns)[:8]}"
            )
        df = df.reset_index()
    if models is None or manifest is None:
        loaded = load_final_models(model_dir)
        models, manifest = loaded["models"], loaded["manifest"]
        if verbose:
            print(f"  models: {manifest.get('model')} trained {manifest.get('created')} "
                  f"on {manifest.get('n_train_rows')} rows, "
                  f"{manifest.get('n_features')} features")

    log2 = predict_log2(df[SEQ_COL], models=models, manifest=manifest)

    out = pd.DataFrame({ID_COL: df[ID_COL].to_numpy(), SEQ_COL: df[SEQ_COL].to_numpy()})
    for cell in CELL_TYPES:
        out[f"rel_{cell}"] = log2_to_rel(log2[f"log2_{cell}"].to_numpy())
    return out[SUBMISSION_COLS]


def check_submission(out: pd.DataFrame) -> None:
    """Last gate before writing: the leaflet's own requirements on the file."""
    if list(out.columns) != SUBMISSION_COLS:
        raise ValueError(f"columns are {list(out.columns)}, expected {SUBMISSION_COLS}")
    for col in REL_COLS:
        vals = out[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"{col} has {int((~np.isfinite(vals)).sum())} non-finite value(s)")
        if not (vals > 0).all():
            raise ValueError(f"{col} has {int((vals <= 0).sum())} non-positive value(s)")
    if out[ID_COL].duplicated().any():
        raise ValueError("duplicated guid(s) in the output")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(SUBMISSION_TEMPLATE),
                    help="submission-format CSV without predictions")
    ap.add_argument("--output", required=True, help="where to write the filled-in CSV")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--train-if-missing", action="store_true",
                    help="fit the models first if --model-dir has none (slow)")
    args = ap.parse_args(argv)

    in_path, out_path, model_dir = Path(args.input), Path(args.output), Path(args.model_dir)
    print(f"input: {in_path}")
    df, n_blank = read_submission_input(in_path)
    print(f"  {len(df)} row(s) to predict" + (f", {n_blank} blank row(s) skipped" if n_blank else ""))

    if args.train_if_missing and not (model_dir / "manifest.json").exists():
        print(f"no models in {model_dir}; fitting on the training table first")
        fit_final_models(model_dir=model_dir)

    if len(df) == 0:
        print("  nothing to predict -- the input has no filled rows. "
              "Writing an empty submission with the header only.")
        out = pd.DataFrame(columns=SUBMISSION_COLS)
    else:
        out = predict_submission(df, model_dir=model_dir)
        check_submission(out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")
    if len(out):
        desc = out[REL_COLS].describe().loc[["min", "50%", "max"]]
        print(desc.to_string(float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
