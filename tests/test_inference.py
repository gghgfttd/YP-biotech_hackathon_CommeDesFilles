"""Tests for the submission deliverable: train_final.py and inference.py.

Everything here runs against a tiny model directory trained on synthetic
sequences inside tmp_path, so the suite stays fast and never touches the real
models/ or data/raw.

Run:  pytest tests/test_inference.py -q
      python tests/test_inference.py        # also works without pytest
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import inference
from inference import (
    SUBMISSION_COLS,
    build_matrix,
    load_manifest,
    load_models,
    predict_rel,
    read_input,
    run,
    validate_predictions,
)
from src.config import CELL_TYPES
from src.models import make_gbm
from train_final import train_final

REL_COLS = [f"rel_{c}" for c in CELL_TYPES]
TINY_KS = (1, 2, 3)          # 2 + 4 + 16 + 64 = 86 columns, fast to build


# --- fixtures ----------------------------------------------------------------

def _synthetic_train(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """A small guid-indexed table shaped like the real training split."""
    rng = np.random.default_rng(seed)
    seqs, guids = [], []
    for i in range(n):
        length = int(rng.integers(120, 300))
        seqs.append("".join(rng.choice(list("ACGT"), size=length)))
        guids.append(f"g{i:04d}")

    frame = pd.DataFrame({"sequence": seqs}, index=pd.Index(guids, name="guid"))
    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])
    for k, cell in enumerate(CELL_TYPES):
        frame[f"log2_{cell}"] = 4.0 * gc - 2.0 + 0.3 * rng.normal(size=n) + k
    # informative missingness, as in the real table (88 rows without hepa)
    frame.loc[frame.index[:7], "log2_hepa"] = np.nan
    return frame


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny trained model directory plus the table it was trained on."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=5, max_leaf_nodes=4, min_samples_leaf=2),
        verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


def _write_input(path: Path, df: pd.DataFrame, n: int | None = None) -> Path:
    """Write a submission-format input CSV (no predictions) from a train table."""
    frame = df.reset_index()[["guid", "sequence"]]
    if n is not None:
        frame = frame.head(n)
    frame.to_csv(path, index=False)
    return path


# --- train_final -------------------------------------------------------------

def test_manifest_records_what_inference_needs(trained):
    m = trained["manifest"]
    assert m["feature_config"] == {"groups": ["kmer"], "ks": list(TINY_KS)}
    assert len(m["feature_columns"]) == m["n_features"]
    assert m["feature_columns"][:2] == ["length", "gc"]
    assert set(m["cells"]) == set(CELL_TYPES)
    for pkg in ("numpy", "pandas", "scikit-learn"):
        assert m["versions"][pkg], f"no recorded version for {pkg}"
    for cell in CELL_TYPES:
        assert (trained["model_dir"] / m["cells"][cell]["model_file"]).exists()


def test_unmeasured_rows_are_dropped_not_imputed(trained):
    """The 7 rows without hepa must be absent from the hepa fit, not filled in."""
    cells = trained["manifest"]["cells"]
    n_rows = len(trained["df"])
    assert cells["mtubes"]["n_rows_trained"] == n_rows
    assert cells["hepa"]["n_rows_trained"] == n_rows - 7
    assert cells["hepa"]["n_rows_dropped_unmeasured"] == 7


# --- the output is ratios, not logarithms ------------------------------------

def test_output_is_ratios_not_logarithms(trained, tmp_path):
    """rel must equal 2 ** (model's log2 output), not the log2 output itself."""
    src = _write_input(tmp_path / "in.csv", trained["df"])
    out = run(src, tmp_path / "out.csv", model_dir=trained["model_dir"], verbose=False)

    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    frame = read_input(src)
    X = build_matrix(frame["sequence"], manifest)

    got = out.set_index("guid")
    any_negative_log2 = False
    for cell in CELL_TYPES:
        log2 = models[cell].predict(X.to_numpy(dtype=float))
        assert np.allclose(got[f"rel_{cell}"].to_numpy(), np.exp2(log2))
        assert np.allclose(np.log2(got[f"rel_{cell}"].to_numpy()), log2)
        # the raw log2 values are NOT what was written
        assert not np.allclose(got[f"rel_{cell}"].to_numpy(), log2)
        assert (got[f"rel_{cell}"] > 0).all()
        any_negative_log2 |= bool((log2 < 0).any())

    # the distinction has teeth only if some log2 prediction is negative: there
    # the two conventions disagree in SIGN, not merely in value, and a submitted
    # logarithm would be rejected outright for not being strictly positive
    assert any_negative_log2, "no negative log2 prediction: the test proves nothing"


def test_submission_has_the_leaflet_columns_in_order(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"])
    out = run(src, tmp_path / "out.csv", model_dir=trained["model_dir"], verbose=False)

    assert list(out.columns) == SUBMISSION_COLS == [
        "guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"
    ]
    assert len(out) == len(trained["df"])
    written = pd.read_csv(tmp_path / "out.csv")
    assert list(written.columns) == SUBMISSION_COLS
    assert np.isfinite(written[REL_COLS].to_numpy()).all()
    assert (written[REL_COLS].to_numpy() > 0).all()


# --- bad predictions are caught ----------------------------------------------

@pytest.mark.parametrize("bad, label", [
    (0.0, "zero"),
    (-1.5, "negative"),
    (np.inf, "inf"),
    (-np.inf, "-inf"),
    (np.nan, "nan"),
])
def test_validate_predictions_rejects(bad, label):
    rel = pd.DataFrame(
        {c: [1.0, 2.0, 3.0] for c in REL_COLS},
        index=pd.Index(["a", "b", "c"], name="guid"),
    )
    rel.loc["b", "rel_tcell"] = bad
    with pytest.raises(ValueError) as e:
        validate_predictions(rel)
    assert "rel_tcell" in str(e.value)
    assert "'b'" in str(e.value)       # the offending guid is named


def test_validate_predictions_accepts_a_clean_frame():
    rel = pd.DataFrame(
        {c: [0.001, 1.0, 1e6] for c in REL_COLS},
        index=pd.Index(["a", "b", "c"], name="guid"),
    )
    validate_predictions(rel)          # must not raise


def test_run_fails_loudly_on_a_broken_model(trained, tmp_path, monkeypatch):
    """A model returning NaN must stop the run, not write a broken submission."""
    class NaNModel:
        def predict(self, X):
            return np.full(len(X), np.nan)

    monkeypatch.setattr(inference, "load_models",
                        lambda manifest, model_dir=None: {c: NaNModel() for c in CELL_TYPES})
    src = _write_input(tmp_path / "in.csv", trained["df"], n=5)
    out = tmp_path / "must_not_exist.csv"
    with pytest.raises(ValueError, match="NaN"):
        run(src, out, model_dir=trained["model_dir"], verbose=False)
    assert not out.exists()


# --- bad input is caught ------------------------------------------------------

def test_missing_columns_raise(tmp_path):
    path = tmp_path / "no_sequence.csv"
    pd.DataFrame({"guid": ["a", "b"], "rel_mtubes": [1.0, 2.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError) as e:
        read_input(path)
    assert "sequence" in str(e.value)

    path2 = tmp_path / "no_guid.csv"
    pd.DataFrame({"sequence": ["ACGT", "TTTT"]}).to_csv(path2, index=False)
    with pytest.raises(ValueError, match="guid"):
        read_input(path2)


def test_duplicate_guids_raise(tmp_path):
    path = tmp_path / "dup.csv"
    pd.DataFrame({"guid": ["a", "b", "a"],
                  "sequence": ["ACGT", "TTTT", "GGCC"]}).to_csv(path, index=False)
    with pytest.raises(ValueError) as e:
        read_input(path)
    assert "duplicated" in str(e.value) and "'a'" in str(e.value)


def test_empty_sequence_raises(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame({"guid": ["a", "b"], "sequence": ["ACGTACGT", "   "]}).to_csv(path, index=False)
    with pytest.raises(ValueError) as e:
        read_input(path)
    assert "empty" in str(e.value) and "'b'" in str(e.value)


def test_missing_sequence_value_raises(tmp_path):
    path = tmp_path / "nan_seq.csv"
    pd.DataFrame({"guid": ["a", "b"], "sequence": ["ACGTACGT", None]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing sequence"):
        read_input(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "head_only.csv"
    path.write_text("guid,sequence\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        read_input(path)


def test_extra_columns_are_ignored(trained, tmp_path):
    """An input already carrying prediction columns is accepted; they are ignored."""
    frame = trained["df"].reset_index()[["guid", "sequence"]].head(6)
    for c in REL_COLS:
        frame[c] = 999.0                      # stale values that must not survive
    path = tmp_path / "with_preds.csv"
    frame.to_csv(path, index=False)

    out = run(path, tmp_path / "out.csv", model_dir=trained["model_dir"], verbose=False)
    assert list(out.columns) == SUBMISSION_COLS
    assert (out[REL_COLS] != 999.0).all().all()


# --- order and subsetting do not change the numbers ---------------------------

def test_shuffled_input_gives_the_same_numbers_per_guid(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"])
    straight = run(src, tmp_path / "a.csv", model_dir=trained["model_dir"],
                   verbose=False).set_index("guid")

    shuffled_frame = pd.read_csv(src).sample(frac=1.0, random_state=7)
    shuffled_path = tmp_path / "shuffled.csv"
    shuffled_frame.to_csv(shuffled_path, index=False)
    shuffled = run(shuffled_path, tmp_path / "b.csv", model_dir=trained["model_dir"],
                   verbose=False).set_index("guid")

    assert list(shuffled.index) == list(shuffled_frame["guid"])   # input order kept
    assert set(shuffled.index) == set(straight.index)
    pd.testing.assert_frame_equal(
        straight[REL_COLS].sort_index(), shuffled[REL_COLS].sort_index()
    )


def test_subsample_gives_the_same_numbers_per_guid(trained, tmp_path):
    """Each row's features depend only on its own sequence, so a subset agrees."""
    src = _write_input(tmp_path / "in.csv", trained["df"])
    full = run(src, tmp_path / "full.csv", model_dir=trained["model_dir"],
               verbose=False).set_index("guid")

    subset_frame = pd.read_csv(src).sample(n=9, random_state=3)
    subset_path = tmp_path / "subset.csv"
    subset_frame.to_csv(subset_path, index=False)
    subset = run(subset_path, tmp_path / "sub.csv", model_dir=trained["model_dir"],
                 verbose=False).set_index("guid")

    assert len(subset) == 9
    pd.testing.assert_frame_equal(
        full.loc[subset.index, REL_COLS], subset[REL_COLS]
    )


def test_unknown_guids_are_fine(trained, tmp_path):
    """The benchmark is sequences we have never seen: nothing may key on train guids."""
    path = tmp_path / "unseen.csv"
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({
        "guid": [f"benchmark-{i}" for i in range(5)],
        "sequence": ["".join(rng.choice(list("ACGT"), size=200)) for _ in range(5)],
    })
    frame.to_csv(path, index=False)

    out = run(path, tmp_path / "out.csv", model_dir=trained["model_dir"], verbose=False)
    assert list(out["guid"]) == list(frame["guid"])
    assert (out[REL_COLS].to_numpy() > 0).all()


# --- the manifest pins the feature matrix -------------------------------------

def test_column_order_mismatch_is_refused(trained, tmp_path):
    """A manifest whose column order differs must stop the run."""
    manifest = json.loads(json.dumps(trained["manifest"]))     # deep copy
    cols = manifest["feature_columns"]
    cols[2], cols[3] = cols[3], cols[2]

    with pytest.raises(ValueError) as e:
        build_matrix(trained["df"]["sequence"].head(3), manifest)
    msg = str(e.value)
    assert "different ORDER" in msg and "position 2" in msg


def test_different_feature_config_is_refused(trained, tmp_path):
    """Building with other k than the models were fitted on must fail, not predict."""
    manifest = json.loads(json.dumps(trained["manifest"]))
    manifest["feature_config"]["ks"] = [1, 2]                  # fewer columns

    with pytest.raises(ValueError) as e:
        build_matrix(trained["df"]["sequence"].head(3), manifest)
    assert "do not match" in str(e.value)


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_final.py"):
        load_manifest(tmp_path)


def test_missing_weights_raise(trained, tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(trained["manifest"]), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="re-run train_final.py"):
        load_models(trained["manifest"], tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# --- bonus task: a specialist trained on one organiser-named cell type -------

@pytest.fixture(scope="module")
def specialist(tmp_path_factory):
    """A model directory holding ONE cell type, as the bonus task asks for."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_hepa")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir, cells=["hepa"],
        model_factory=make_gbm(max_iter=5, max_leaf_nodes=4, min_samples_leaf=2),
        verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


def test_specialist_manifest_covers_one_cell(specialist):
    m = specialist["manifest"]
    assert list(m["cells"]) == ["hepa"]
    assert m["specialist"] is True
    # the hepa model is still fitted only on measured rows, as in the main task
    assert m["cells"]["hepa"]["n_rows_dropped_unmeasured"] == 7


def test_full_manifest_is_not_marked_specialist(trained):
    assert trained["manifest"]["specialist"] is False
    assert sorted(trained["manifest"]["cells"]) == sorted(CELL_TYPES)


def test_specialist_writes_only_its_own_rel_column(specialist, tmp_path):
    src = _write_input(tmp_path / "bench.csv", specialist["df"], n=12)
    out = run(src, tmp_path / "sub.csv", model_dir=specialist["model_dir"], verbose=False)
    assert list(out.columns) == ["guid", "sequence", "rel_hepa"]
    assert len(out) == 12
    assert (out["rel_hepa"] > 0).all() and np.isfinite(out["rel_hepa"]).all()


def test_specialist_matches_the_full_pipeline_on_that_cell(trained, specialist, tmp_path):
    """Per-cell models are independent, so the specialist must reproduce the
    full run's numbers for its own cell -- not merely come close."""
    src = _write_input(tmp_path / "bench.csv", trained["df"], n=20)
    full = run(src, tmp_path / "full.csv", model_dir=trained["model_dir"], verbose=False)
    spec = run(src, tmp_path / "spec.csv", model_dir=specialist["model_dir"], verbose=False)
    merged = full[["guid", "rel_hepa"]].merge(spec[["guid", "rel_hepa"]], on="guid",
                                              suffixes=("_full", "_spec"))
    assert len(merged) == 20
    assert np.allclose(merged["rel_hepa_full"], merged["rel_hepa_spec"], rtol=0, atol=0)


def test_unknown_cell_type_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown cell type"):
        train_final(_synthetic_train(), groups=["kmer"], ks=TINY_KS,
                    model_dir=tmp_path / "m", cells=["liver"], verbose=False)


def test_empty_cell_list_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no cell types"):
        train_final(_synthetic_train(), groups=["kmer"], ks=TINY_KS,
                    model_dir=tmp_path / "m", cells=[], verbose=False)


def test_manifest_naming_an_unknown_cell_is_refused(specialist, tmp_path):
    m = dict(specialist["manifest"])
    m["cells"] = {"liver": {"model_file": "model_liver.joblib"}}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="not in"):
        load_models(load_manifest(tmp_path), tmp_path)


def test_submission_cols_keeps_the_leaflet_order():
    assert inference.submission_cols(CELL_TYPES) == SUBMISSION_COLS
    assert inference.submission_cols(["hepa"]) == ["guid", "sequence", "rel_hepa"]
    # order follows the leaflet, not the order the cells were handed in
    assert inference.submission_cols(["hepa", "mtubes"]) == \
        ["guid", "sequence", "rel_mtubes", "rel_hepa"]
