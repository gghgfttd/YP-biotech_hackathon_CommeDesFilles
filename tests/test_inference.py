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
    BlankTemplateError,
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

# The fixtures deliberately do NOT use a near-degenerate model. Block 4 is a
# RANK statistic on y_c - y_c'; adding the same shift to both is exact in real
# arithmetic but can round by one ulp, which only matters where predictions are
# tied. A 4-iteration, 4-leaf model emits ~7 distinct values over 60 rows, so
# ties are everywhere and tie-breaking moves block 4 by 0.05; at 80 iterations
# and 16 leaves all 60 predictions are distinct and the invariance is exact,
# which is the regime the real 1686-row models are in.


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
    # cluster and active_mtubes let make_folds build a grouped, stratified split,
    # so the fixtures exercise the real out-of-fold path for the head statistics
    # and the calibration rather than their fallbacks
    frame["cluster"] = rng.integers(0, max(n // 3, 2), size=n)
    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])
    # gc standardised then scaled wide, so every cell straddles zero: each has
    # both actives and inactives (needed by the common heads), predictions keep
    # both signs ("ratios, not logarithms" stays testable), and the target is
    # still a learnable function of the features
    gc_z = (gc - gc.mean()) / gc.std()
    for k, cell in enumerate(CELL_TYPES):
        frame[f"log2_{cell}"] = 3.0 * gc_z + 0.3 * rng.normal(size=n) + (k - 1) * 0.5
    # informative missingness, as in the real table (88 rows without hepa)
    frame.loc[frame.index[:7], "log2_hepa"] = np.nan
    for cell in CELL_TYPES:
        frame[f"active_{cell}"] = (frame[f"log2_{cell}"] > 0).astype(float)
    return frame


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny trained model directory plus the table it was trained on."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        pooled_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        head_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


@pytest.fixture(scope="module")
def trained_separate(tmp_path_factory):
    """A model directory trained with --separate-only: no pooled model at all."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_sep")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        pooled=False, common=False, verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


def _without_calibration(manifest: dict) -> dict:
    """A copy of the manifest with the shared-slope calibration switched off.

    Used by tests that are about some OTHER component: the calibration has its
    own tests, and leaving it on here would mean every expected value needed the
    affine map applied by hand.
    """
    out = json.loads(json.dumps(manifest))
    out["calibration"] = None
    return out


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
    expected_log2 = inference.predict_log2(X, models, manifest, verbose=False)
    for cell in CELL_TYPES:
        log2 = expected_log2[f"log2_{cell}"].to_numpy()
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

    monkeypatch.setattr(
        inference, "load_models",
        lambda manifest, model_dir=None: {
            "separate": {c: NaNModel() for c in CELL_TYPES}, "pooled": None})
    src = _write_input(tmp_path / "in.csv", trained["df"], n=5)
    out = tmp_path / "must_not_exist.csv"
    with pytest.raises(ValueError, match="non-finite|NaN"):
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


def test_blank_template_is_a_message_not_a_traceback(tmp_path, capsys):
    """The shipped submission_template.csv: rows, but no guid anywhere."""
    path = tmp_path / "submission_template.csv"
    pd.DataFrame({"guid": [None, None, None], "sequence": [None, None, None],
                  "rel_mtubes": [None] * 3}).to_csv(path, index=False)

    with pytest.raises(BlankTemplateError) as e:
        read_input(path)
    assert "blank" in str(e.value) and "benchmark" in str(e.value)

    # main() answers it with one sentence on stderr and a non-zero exit code
    code = inference.main(["--input", str(path), "--output", str(tmp_path / "out.csv")])
    assert code == 2
    err = capsys.readouterr().err
    assert "blank" in err and "traceback" not in err.lower()
    assert not (tmp_path / "out.csv").exists()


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


# --- the ensemble ------------------------------------------------------------

def test_manifest_records_the_ensemble(trained):
    ens = trained["manifest"]["ensemble"]
    assert ens is not None
    assert ens["alpha"] == 0.5
    assert ens["pooled_model_file"] == "model_pooled.joblib"
    assert (trained["model_dir"] / ens["pooled_model_file"]).exists()
    # long-format columns = wide features + the three one-hot cell columns
    wide = trained["manifest"]["feature_columns"]
    assert ens["pooled_feature_columns"][:len(wide)] == wide
    assert ens["pooled_feature_columns"][len(wide):] == ens["cell_columns"]
    assert ens["cell_columns"] == [f"cell_{c}" for c in CELL_TYPES]
    # one long row per measurement, nothing imputed
    assert ens["n_rows_trained"] == sum(ens["rows_per_cell"].values())
    assert ens["rows_per_cell"]["hepa"] < ens["rows_per_cell"]["mtubes"]


def test_prediction_is_the_average_of_both_components(trained, tmp_path):
    """final log2 must be exactly alpha*per-cell + (1-alpha)*pooled."""
    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    plain = _without_calibration(manifest)
    blended = inference.predict_log2(X, models, plain, verbose=False)
    alpha = manifest["ensemble"]["alpha"]
    shift = inference.common_component(X, models, manifest).to_numpy()

    for cell in CELL_TYPES:
        sep = models["separate"][cell].predict(X.to_numpy(dtype=float))
        pooled = models["pooled"].predict(
            inference._pooled_matrix(X, cell, manifest))
        assert np.allclose(blended[f"log2_{cell}"].to_numpy(),
                           alpha * sep + (1 - alpha) * pooled + shift)
        # the blend is genuinely different from either component
        assert not np.allclose(blended[f"log2_{cell}"].to_numpy(), sep)
        assert not np.allclose(blended[f"log2_{cell}"].to_numpy(), pooled)


def test_pooled_matrix_marks_the_right_cell(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"], n=4)
    manifest = load_manifest(trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)
    n_wide = len(manifest["feature_columns"])

    for i, cell in enumerate(CELL_TYPES):
        M = inference._pooled_matrix(X, cell, manifest)
        assert M.shape == (len(X), manifest["ensemble"]["n_pooled_features"])
        onehot = M[:, n_wide:]
        assert (onehot.sum(axis=1) == 1).all()
        assert (onehot[:, i] == 1).all()
        np.testing.assert_allclose(M[:, :n_wide], X.to_numpy(dtype=float))


def test_separate_only_skips_the_pooled_model(trained, tmp_path):
    """The fallback must reproduce the per-cell models exactly."""
    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    only = inference.predict_log2(X, models, manifest, use_ensemble=False,
                                  verbose=False)
    for cell in CELL_TYPES:
        sep = models["separate"][cell].predict(X.to_numpy(dtype=float))
        np.testing.assert_allclose(only[f"log2_{cell}"].to_numpy(), sep)

    ens_out = run(src, tmp_path / "e.csv", model_dir=trained["model_dir"],
                  verbose=False)
    sep_out = run(src, tmp_path / "s.csv", model_dir=trained["model_dir"],
                  use_ensemble=False, verbose=False)
    assert list(ens_out.columns) == list(sep_out.columns) == SUBMISSION_COLS
    assert not np.allclose(ens_out[REL_COLS].to_numpy(),
                           sep_out[REL_COLS].to_numpy())


def test_separate_only_training_produces_no_ensemble(trained_separate, tmp_path):
    """pooled=False must leave a usable, ensemble-free model directory."""
    assert trained_separate["manifest"]["ensemble"] is None
    assert not (trained_separate["model_dir"] / "model_pooled.joblib").exists()

    src = _write_input(tmp_path / "in.csv", trained_separate["df"], n=8)
    out = run(src, tmp_path / "out.csv", model_dir=trained_separate["model_dir"],
              verbose=False)
    assert list(out.columns) == SUBMISSION_COLS
    assert (out[REL_COLS].to_numpy() > 0).all()
    assert np.isfinite(out[REL_COLS].to_numpy()).all()


def test_missing_pooled_weights_raise_a_useful_error(trained, tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(trained["manifest"]), encoding="utf-8")
    for cell in CELL_TYPES:
        (tmp_path / f"model_{cell}.joblib").write_bytes(
            (trained["model_dir"] / f"model_{cell}.joblib").read_bytes())
    with pytest.raises(FileNotFoundError, match="separate-only"):
        load_models(trained["manifest"], tmp_path)


def test_train_final_rejects_a_bad_alpha():
    df = _synthetic_train(n=20)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            train_final(df, groups=["kmer"], ks=(1,), model_dir=None, alpha=bad)


# --- the shared cross-cell component -----------------------------------------

@pytest.fixture(scope="module")
def trained_w0(tmp_path_factory):
    """Same models, but the common component disabled (w = 0)."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_w0")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        pooled_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        w_common=0.0, verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


def test_manifest_records_the_common_head(trained):
    head = trained["manifest"]["common_head"]
    assert head is not None
    assert head["w"] == 0.4
    assert set(head["head_files"]) == set(CELL_TYPES)
    for cell in CELL_TYPES:
        assert (trained["model_dir"] / head["head_files"][cell]).exists()
        st = head["stats"][cell]
        assert np.isfinite(st["mean"]) and st["sd"] > 0
    # heads take the same wide matrix as the per-cell models
    assert head["feature_columns"] == trained["manifest"]["feature_columns"]
    assert head["stats_source"] in {"oof", "insample"}
    assert np.isclose(head["mean_sd"],
                      np.mean([head["stats"][c]["sd"] for c in CELL_TYPES]))
    # heads saw only the actives
    for cell in CELL_TYPES:
        n_act = int((trained["df"][f"log2_{cell}"] > 0).sum())
        assert head["n_actives_trained"][cell] == n_act


def test_common_component_is_identical_for_every_cell(trained, tmp_path):
    """The whole point: block 4 cannot move, because every cell gets one shift."""
    from src.metrics import score

    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    shift = inference.common_component(X, models, manifest)
    assert np.abs(shift.to_numpy()).max() > 1e-9, "the component must do something"
    # one number per sequence, not one per (sequence, cell)
    assert shift.shape == (len(X),)

    plain = _without_calibration(manifest)      # калібровка має власні тести
    with_common = inference.predict_log2(X, models, plain, verbose=False)
    alpha = manifest["ensemble"]["alpha"]
    values = X.to_numpy(dtype=float)
    base = pd.DataFrame(index=X.index, dtype=float)
    for cell in CELL_TYPES:
        sep = models["separate"][cell].predict(values)
        pooled = models["pooled"].predict(inference._pooled_matrix(X, cell, manifest))
        base[f"log2_{cell}"] = alpha * sep + (1 - alpha) * pooled

    # the component genuinely changes the predictions ...
    assert not np.allclose(with_common.to_numpy(), base.to_numpy())

    # ... but leaves every pairwise difference alone, to floating-point noise
    for a, b in [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]:
        np.testing.assert_allclose(
            (with_common[f"log2_{a}"] - with_common[f"log2_{b}"]).to_numpy(),
            (base[f"log2_{a}"] - base[f"log2_{b}"]).to_numpy(),
            rtol=0, atol=1e-12)

    # and the claim that actually matters: block 4 of the leaflet is unchanged.
    # Exact equality is legitimate here only because the fixture's predictions
    # carry no ties (see the note by TINY_KS).
    truth = trained["df"][[f"log2_{c}" for c in CELL_TYPES]]
    s_with = score(truth, with_common, verbose=False)
    s_base = score(truth, base, verbose=False)
    assert s_with["block4_discrimination"] == s_base["block4_discrimination"]
    assert s_with["block4_pairs"] == s_base["block4_pairs"]


def test_w_zero_reproduces_the_previous_submission_bitwise(trained_w0, tmp_path):
    """Insurance against a mistake in wiring the component in at all."""
    head = trained_w0["manifest"]["common_head"]
    assert head is None or float(head["w"]) == 0.0

    src = _write_input(tmp_path / "in.csv", trained_w0["df"])
    manifest = load_manifest(trained_w0["model_dir"])
    models = load_models(manifest, trained_w0["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    # what the ensemble alone produces, component bypassed entirely
    values = X.to_numpy(dtype=float)
    alpha = manifest["ensemble"]["alpha"]
    expected = {}
    for cell in CELL_TYPES:
        sep = models["separate"][cell].predict(values)
        pooled = models["pooled"].predict(inference._pooled_matrix(X, cell, manifest))
        expected[cell] = alpha * sep + (1 - alpha) * pooled

    got = inference.predict_log2(X, models, _without_calibration(manifest),
                                 verbose=False)
    for cell in CELL_TYPES:
        np.testing.assert_array_equal(got[f"log2_{cell}"].to_numpy(), expected[cell])

    # through run() the calibration IS applied, so the expected ratio carries it
    cal = inference.apply_calibration(
        pd.DataFrame(expected, index=X.index).rename(
            columns={c: f"log2_{c}" for c in CELL_TYPES}), manifest)
    out = run(src, tmp_path / "out.csv", model_dir=trained_w0["model_dir"],
              verbose=False).set_index("guid")
    for cell in CELL_TYPES:
        np.testing.assert_array_equal(out[f"rel_{cell}"].to_numpy(),
                                      np.exp2(cal[f"log2_{cell}"].to_numpy()))


def test_head_column_order_is_checked_positionally(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"], n=4)
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    tampered = json.loads(json.dumps(manifest))
    cols = tampered["common_head"]["feature_columns"]
    cols[1], cols[2] = cols[2], cols[1]
    with pytest.raises(ValueError, match="common-head feature columns"):
        inference.common_component(X, models, tampered)

    tampered2 = json.loads(json.dumps(manifest))
    tampered2["common_head"]["feature_columns"] = cols[:-1]
    with pytest.raises(ValueError, match="common-head feature columns"):
        inference.common_component(X, models, tampered2)


def test_separate_only_also_skips_the_common_component(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    only = inference.predict_log2(X, models, manifest, use_ensemble=False,
                                  verbose=False)
    for cell in CELL_TYPES:
        np.testing.assert_allclose(
            only[f"log2_{cell}"].to_numpy(),
            models["separate"][cell].predict(X.to_numpy(dtype=float)))


def test_missing_head_weights_raise(trained, tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(trained["manifest"]),
                                            encoding="utf-8")
    for name in ([f"model_{c}.joblib" for c in CELL_TYPES]
                 + ["model_pooled.joblib"]):
        (tmp_path / name).write_bytes((trained["model_dir"] / name).read_bytes())
    with pytest.raises(FileNotFoundError, match="common head"):
        load_models(trained["manifest"], tmp_path)


def test_bad_sd_in_the_manifest_is_refused(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"], n=3)
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)
    broken = json.loads(json.dumps(manifest))
    broken["common_head"]["stats"]["tcell"]["sd"] = 0.0
    with pytest.raises(ValueError, match="non-positive sd"):
        inference.common_component(X, models, broken)


def test_train_final_rejects_a_negative_w_common():
    df = _synthetic_train(n=20)
    with pytest.raises(ValueError, match="w_common"):
        train_final(df, groups=["kmer"], ks=(1,), model_dir=None, w_common=-0.5)


# --- shared-slope calibration -------------------------------------------------

@pytest.fixture(scope="module")
def trained_nocal(tmp_path_factory):
    """Same models with the calibration disabled, for the s = 1 comparison."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_nocal")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        pooled_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        head_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        calibrate=False, verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


def test_manifest_records_the_calibration(trained):
    cal = trained["manifest"]["calibration"]
    assert cal is not None
    assert cal["slope"] > 0
    assert set(cal["offsets"]) == set(CELL_TYPES)
    assert cal["source"] == "oof"
    for cell in CELL_TYPES:
        d = cal["per_cell"][cell]
        assert d["n_active"] > 0
        assert d["r_hi_local"] > 0
        # the whole point: the fitted map lowers RMSE on the actives
        assert d["rmse_after"] < d["rmse_before"]
    # the official constants are recorded alongside, never replaced
    from src.metrics import R_HI, R_LO
    assert cal["official_r_hi"] == dict(R_HI) and cal["r_lo"] == R_LO


def test_identity_calibration_reproduces_the_uncalibrated_output(trained, tmp_path):
    """s = 1, a_c = 0 must be a no-op, bit for bit. Insurance on the wiring."""
    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    identity = json.loads(json.dumps(manifest))
    identity["calibration"]["slope"] = 1.0
    identity["calibration"]["offsets"] = {c: 0.0 for c in CELL_TYPES}

    no_cal = json.loads(json.dumps(manifest))
    no_cal["calibration"] = None

    got = inference.predict_log2(X, models, identity, verbose=False)
    want = inference.predict_log2(X, models, no_cal, verbose=False)
    for cell in CELL_TYPES:
        np.testing.assert_array_equal(got[f"log2_{cell}"].to_numpy(),
                                      want[f"log2_{cell}"].to_numpy())


def test_calibration_changes_predictions_but_not_the_ranking(trained, tmp_path):
    from src.metrics import score

    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    no_cal = json.loads(json.dumps(manifest))
    no_cal["calibration"] = None
    before = inference.predict_log2(X, models, no_cal, verbose=False)
    after = inference.predict_log2(X, models, manifest, verbose=False)

    assert not np.allclose(before.to_numpy(), after.to_numpy())
    truth = trained["df"][[f"log2_{c}" for c in CELL_TYPES]]
    s0, s1 = score(truth, before, verbose=False), score(truth, after, verbose=False)
    assert s1["block1_accuracy"] == s0["block1_accuracy"]
    assert s1["block2_rank"] == s0["block2_rank"]
    assert s1["block4_discrimination"] == s0["block4_discrimination"]
    assert s1["block4_pairs"] == s0["block4_pairs"]


def test_separate_only_skips_the_calibration(trained, tmp_path):
    src = _write_input(tmp_path / "in.csv", trained["df"])
    manifest = load_manifest(trained["model_dir"])
    models = load_models(manifest, trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)

    only = inference.predict_log2(X, models, manifest, use_ensemble=False,
                                  verbose=False)
    for cell in CELL_TYPES:
        np.testing.assert_allclose(
            only[f"log2_{cell}"].to_numpy(),
            models["separate"][cell].predict(X.to_numpy(dtype=float)))


def test_no_calibration_training_leaves_the_manifest_clean(trained_nocal, tmp_path):
    assert trained_nocal["manifest"]["calibration"] is None
    src = _write_input(tmp_path / "in.csv", trained_nocal["df"], n=8)
    out = run(src, tmp_path / "out.csv", model_dir=trained_nocal["model_dir"],
              verbose=False)
    assert list(out.columns) == SUBMISSION_COLS
    assert (out[REL_COLS].to_numpy() > 0).all()


@pytest.mark.parametrize("bad", [0.0, -0.5])
def test_non_positive_slope_is_refused(trained, tmp_path, bad):
    src = _write_input(tmp_path / "in.csv", trained["df"], n=4)
    manifest = load_manifest(trained["model_dir"])
    X = build_matrix(read_input(src)["sequence"], manifest)
    broken = json.loads(json.dumps(manifest))
    broken["calibration"]["slope"] = bad
    with pytest.raises(ValueError, match="not.*positive"):
        inference.apply_calibration(
            pd.DataFrame({f"log2_{c}": [0.0] * len(X) for c in CELL_TYPES},
                         index=X.index), broken)


def test_fit_shared_slope_is_the_least_squares_solution():
    """The closed form must match a brute-force search over s."""
    from train_final import fit_shared_slope

    rng = np.random.default_rng(0)
    n = 300
    idx = pd.Index([f"g{i:04d}" for i in range(n)], name="guid")
    truth = pd.DataFrame({f"log2_{c}": rng.normal(1.0, 1.0, n) for c in CELL_TYPES},
                         index=idx)
    pred = pd.DataFrame({f"log2_{c}": 0.3 * truth[f"log2_{c}"] + rng.normal(0, 0.5, n)
                         for c in CELL_TYPES}, index=idx)

    s_hat, a_hat = fit_shared_slope(pred, truth)

    def sse(s):
        total = 0.0
        for c in CELL_TYPES:
            t = f"log2_{c}"
            m = (truth[t] > 0).to_numpy()
            x, y = pred.loc[m, t].to_numpy(), truth.loc[m, t].to_numpy()
            a = y.mean() - s * x.mean()          # optimal offset for this s
            total += float(((a + s * x - y) ** 2).sum())
        return total

    grid = np.linspace(max(s_hat - 0.5, 1e-6), s_hat + 0.5, 2001)
    assert abs(grid[int(np.argmin([sse(g) for g in grid]))] - s_hat) < 1e-3
    assert sse(s_hat) <= min(sse(g) for g in grid) + 1e-9
