"""Tests for src.final_models and inference.py: the submission path end to end.

Runs standalone (`python tests/test_inference.py`) and under pytest.

Everything here uses a tiny synthetic table and the cheap ridge configuration
with k = 1 only, so the whole file runs in seconds; the point is the contract of
the submission file, not model quality.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference
from src.config import CELL_TYPES, ID_COL, REL_COLS, SEQ_COL
from src.final_models import (
    MANIFEST_NAME,
    fit_final_models,
    load_final_models,
    log2_to_rel,
    model_path,
    predict_log2,
)
from src.models import make_ridge

SMALL = {"groups": ("kmer",), "ks": (1,)}      # 6 features: length, gc, k1_A..k1_T


def make_table(n_rows: int = 60, seed: int = 0) -> pd.DataFrame:
    """Synthetic training table indexed by guid, with sequences and missing hepa."""
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(list("ACGT"), size=int(rng.integers(60, 200))))
            for _ in range(n_rows)]
    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])
    df = pd.DataFrame({
        ID_COL: [f"g{i:05d}" for i in range(n_rows)],
        SEQ_COL: seqs,
        # a real signal, so the fitted models are not degenerate
        "log2_mtubes": 3 * gc + rng.normal(scale=0.2, size=n_rows),
        "log2_tcell": -2 * gc + rng.normal(scale=0.2, size=n_rows),
        "log2_hepa": rng.normal(size=n_rows),
    }).set_index(ID_COL)
    df.loc[df.index[:8], "log2_hepa"] = np.nan     # mirror the 88 unmeasured hepa rows
    return df


def fit_small(tmp: Path, df: pd.DataFrame | None = None) -> dict:
    df = make_table() if df is None else df
    return fit_final_models(df, model_dir=tmp, model_factory=make_ridge(),
                            verbose=False, **SMALL)


def submission_input(df: pd.DataFrame, path: Path, blank_rows: int = 0) -> Path:
    """Write an input CSV in submission format: ids and sequences, no predictions."""
    out = pd.DataFrame({ID_COL: df.index, SEQ_COL: df[SEQ_COL].to_numpy(),
                        "rel_mtubes": "", "rel_tcell": "", "rel_hepa": ""})
    if blank_rows:
        pad = pd.DataFrame({c: [""] * blank_rows for c in out.columns})
        out = pd.concat([out, pad], ignore_index=True)
    out.to_csv(path, index=False)
    return path


# ----------------------------------------------------------- fitting / saving

def test_fit_writes_one_model_per_cell_and_a_manifest():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        res = fit_small(tmp)
        for cell in CELL_TYPES:
            assert model_path(cell, tmp).exists(), cell
        assert (tmp / MANIFEST_NAME).exists()

        man = json.loads((tmp / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert man["cells"] == CELL_TYPES
        assert man["ks"] == [1] and man["feature_groups"] == ["kmer"]
        assert man["n_features"] == len(man["feature_columns"]) == 6
        # hepa is fitted only on measured rows; the others on all of them
        assert man["n_fit_rows"] == {"mtubes": 60, "tcell": 60, "hepa": 52}
        assert man["n_train_rows"] == 60
        assert res["manifest"] == man
    print("  ok: one model per cell, manifest pins features and fitted row counts")


def test_hepa_model_never_sees_unmeasured_rows():
    """The 8 NaN-hepa rows must be dropped for hepa only, not imputed."""
    df = make_table()
    df.loc[df.index[:8], "log2_hepa"] = np.nan
    with tempfile.TemporaryDirectory() as d:
        man = fit_small(Path(d), df)["manifest"]
    assert man["n_fit_rows"]["hepa"] == int(df["log2_hepa"].notna().sum()) == 52
    assert man["n_fit_rows"]["mtubes"] == len(df)
    print("  ok: hepa fitted on measured rows only, other cells on all rows")


def test_load_without_training_says_what_to_run():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(FileNotFoundError, match="train_final.py"):
            load_final_models(Path(d))
    print("  ok: loading an empty model dir names the command to run")


def test_predict_rejects_a_changed_feature_configuration():
    """A manifest from other features must not be fed to the saved models."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        res = fit_small(tmp)
        man = dict(res["manifest"], ks=[1, 2],
                   feature_columns=res["manifest"]["feature_columns"] + ["k2_AA"])
        with pytest.raises(ValueError, match="feature columns do not match"):
            predict_log2(["ACGT" * 20], models=res["models"], manifest=man)
    print("  ok: a feature/manifest mismatch raises instead of predicting")


# ------------------------------------------------------------- the ratio rule

def test_rel_is_two_to_the_log2_and_strictly_positive():
    vals = np.array([-3.0, -0.5, 0.0, 0.5, 4.0])
    rel = log2_to_rel(vals)
    assert np.allclose(rel, 2.0 ** vals)
    assert np.isfinite(rel).all() and (rel > 0).all()
    # an absurd prediction is clipped, never turned into inf or 0
    extreme = log2_to_rel(np.array([-1e9, 1e9]))
    assert np.isfinite(extreme).all() and (extreme > 0).all()
    with pytest.raises(ValueError, match="non-finite"):
        log2_to_rel(np.array([0.0, np.nan]))
    print("  ok: rel = 2 ** log2, finite and strictly positive, NaN refused")


def test_submission_is_ratios_not_log2():
    """Guards the single easiest way to lose every point: submitting log2."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        res = fit_small(tmp)
        df = make_table()
        out = inference.predict_submission(df.head(10), model_dir=tmp, verbose=False)
        log2 = predict_log2(df.head(10)[SEQ_COL], models=res["models"],
                            manifest=res["manifest"])
        for cell in CELL_TYPES:
            assert np.allclose(out[f"rel_{cell}"].to_numpy(),
                               2.0 ** log2[f"log2_{cell}"].to_numpy())
        inference.check_submission(out)
    print("  ok: the written columns are ratios of the predicted log2")


def test_check_submission_catches_bad_values():
    ok = pd.DataFrame({ID_COL: ["a", "b"], SEQ_COL: ["ACGT", "TGCA"],
                       "rel_mtubes": [1.0, 2.0], "rel_tcell": [1.0, 2.0],
                       "rel_hepa": [1.0, 2.0]})
    inference.check_submission(ok)
    for bad_value, match in ((0.0, "non-positive"), (-1.0, "non-positive"),
                             (np.inf, "non-finite"), (np.nan, "non-finite")):
        bad = ok.copy()
        bad.loc[0, "rel_hepa"] = bad_value
        with pytest.raises(ValueError, match=match):
            inference.check_submission(bad)
    dup = ok.copy()
    dup[ID_COL] = ["a", "a"]
    with pytest.raises(ValueError, match="duplicated"):
        inference.check_submission(dup)
    print("  ok: zero, negative, inf, NaN and duplicated guids are all caught")


# ------------------------------------------------------------- input handling

def test_row_order_and_row_count_do_not_matter():
    """Predictions follow the guid, not the position, and any subset works."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fit_small(tmp)
        df = make_table()
        full = inference.predict_submission(df, model_dir=tmp, verbose=False)
        shuffled = df.sample(frac=1.0, random_state=7)
        mixed = inference.predict_submission(shuffled, model_dir=tmp, verbose=False)
        subset = inference.predict_submission(df.iloc[[5, 1, 40]], model_dir=tmp, verbose=False)

        assert list(mixed[ID_COL]) == list(shuffled.index)      # input order kept
        joined = full.set_index(ID_COL)[REL_COLS].join(
            mixed.set_index(ID_COL)[REL_COLS], lsuffix="_a", rsuffix="_b")
        for col in REL_COLS:
            assert np.allclose(joined[f"{col}_a"], joined[f"{col}_b"])
        for g in subset[ID_COL]:
            a = subset.set_index(ID_COL).loc[g, REL_COLS].to_numpy(dtype=float)
            b = full.set_index(ID_COL).loc[g, REL_COLS].to_numpy(dtype=float)
            assert np.allclose(a, b)
    print("  ok: same guid -> same numbers, whatever the order or the row count")


def test_blank_template_rows_are_skipped():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        df = make_table()
        path = submission_input(df.head(5), tmp / "in.csv", blank_rows=12)
        rows, n_blank = inference.read_submission_input(path)
    assert len(rows) == 5 and n_blank == 12
    print("  ok: the template's empty padding rows are dropped, not predicted")


def test_missing_columns_and_empty_sequences_are_errors():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pd.DataFrame({"id": ["a"], "seq": ["ACGT"]}).to_csv(tmp / "wrong.csv", index=False)
        with pytest.raises(ValueError, match="submission format"):
            inference.read_submission_input(tmp / "wrong.csv")

        pd.DataFrame({ID_COL: ["a", "b"], SEQ_COL: ["ACGT", ""]}).to_csv(
            tmp / "hole.csv", index=False)
        with pytest.raises(ValueError, match="no sequence"):
            inference.read_submission_input(tmp / "hole.csv")

        pd.DataFrame({ID_COL: ["a", "a"], SEQ_COL: ["ACGT", "ACGT"]}).to_csv(
            tmp / "dup.csv", index=False)
        with pytest.raises(ValueError, match="duplicated"):
            inference.read_submission_input(tmp / "dup.csv")
    print("  ok: wrong columns, a missing sequence and duplicated guids all raise")


# -------------------------------------------------------------------- the CLI

def test_cli_fills_the_template_and_writes_valid_rows():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fit_small(tmp)
        df = make_table()
        in_path = submission_input(df.head(7), tmp / "in.csv", blank_rows=3)
        out_path = tmp / "sub.csv"
        rc = inference.main(["--input", str(in_path), "--output", str(out_path),
                             "--model-dir", str(tmp)])
        assert rc == 0

        out = pd.read_csv(out_path)
        assert list(out.columns) == [ID_COL, SEQ_COL] + REL_COLS
        assert len(out) == 7                                    # blanks dropped
        assert list(out[ID_COL]) == list(df.head(7).index)
        assert list(out[SEQ_COL]) == list(df.head(7)[SEQ_COL])
        for col in REL_COLS:
            v = out[col].to_numpy(dtype=float)
            assert np.isfinite(v).all() and (v > 0).all()
    print("  ok: the CLI writes a valid submission file from a template")


def test_cli_on_an_all_blank_template_writes_a_header_only():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fit_small(tmp)
        pd.DataFrame({c: [""] * 4 for c in [ID_COL, SEQ_COL] + REL_COLS}).to_csv(
            tmp / "empty.csv", index=False)
        out_path = tmp / "sub.csv"
        assert inference.main(["--input", str(tmp / "empty.csv"),
                               "--output", str(out_path), "--model-dir", str(tmp)]) == 0
        out = pd.read_csv(out_path)
    assert len(out) == 0 and list(out.columns) == [ID_COL, SEQ_COL] + REL_COLS
    print("  ok: an input with no filled rows yields the header alone, no invented rows")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(f"{fn.__name__} ...")
        fn()
    print(f"\nall {len(tests)} tests passed")
