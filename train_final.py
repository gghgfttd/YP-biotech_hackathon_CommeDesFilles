#!/usr/bin/env python
"""Fit the submission models on the whole training table and save them.

    python train_final.py                        # -> models/final_{cell}.joblib + manifest.json
    python train_final.py --model-dir /tmp/m     # somewhere else
    python train_final.py --model ridge          # the ridge configuration instead of GBM

Separate from inference.py on purpose: fitting takes minutes, predicting must
not. inference.py only loads what this wrote.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # import src.* when run directly

from src.cv import load_train                              # noqa: E402
from src.final_models import (                             # noqa: E402
    DEFAULT_MODEL_DIR,
    FEATURE_GROUPS_FINAL,
    KS_FINAL,
    fit_final_models,
)
from src.features import FEATURE_GROUPS                    # noqa: E402
from src.models import make_gbm, make_ridge                # noqa: E402

FACTORIES = {"gbm": make_gbm, "ridge": make_ridge}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default=None,
                    help="training table (TSV); default data/raw/WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--model", default="gbm", choices=sorted(FACTORIES))
    ap.add_argument("--groups", nargs="+", default=list(FEATURE_GROUPS_FINAL),
                    choices=sorted(FEATURE_GROUPS))
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS_FINAL))
    args = ap.parse_args(argv)

    df = load_train(Path(args.train) if args.train else None)
    print(f"train rows: {len(df)}  model: {args.model}  "
          f"groups: {args.groups}  ks: {args.ks}")

    t0 = time.perf_counter()
    fit_final_models(df, model_dir=Path(args.model_dir),
                     model_factory=FACTORIES[args.model](),
                     groups=tuple(args.groups), ks=tuple(args.ks))
    print(f"done in {time.perf_counter() - t0:.1f}s -> {args.model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
