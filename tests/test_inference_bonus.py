"""Tests for the bonus task: a specialist trained on one cell type.

These are the tests from the bonus commit (71cfa7d), kept working after the
specialist path moved out of inference.py into inference_bonus.py so that the
main submission's ensemble could stay intact. Two of them had to change in
substance, and both changes are marked where they happen:

* the specialist is now compared against the main pipeline's --separate-only
  output rather than its default output, because the default now carries the
  ensemble and the shared component while a specialist is exactly its per-cell
  model;
* `submission_cols` and the subset-tolerant model loading now live in
  inference_bonus.

Runs standalone (`python tests/test_inference_bonus.py`) and under pytest.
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

import inference_bonus
from inference import SUBMISSION_COLS, load_manifest
from inference_bonus import load_specialist_models, run, submission_cols
from src.config import CELL_TYPES
from src.models import make_gbm
from train_final import train_final

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_inference import TINY_KS, _synthetic_train, _write_input


@pytest.fixture(scope="module")
def specialist(tmp_path_factory):
    """A model directory holding ONE cell type, as the bonus task asks for."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_hepa")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir, cells=["hepa"],
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """The main submission's model directory, for the cross-check below."""
    df = _synthetic_train()
    model_dir = tmp_path_factory.mktemp("models_full")
    manifest = train_final(
        df, groups=["kmer"], ks=TINY_KS, model_dir=model_dir,
        model_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        pooled_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        head_factory=make_gbm(max_iter=80, max_leaf_nodes=16, min_samples_leaf=2),
        verbose=False,
    )
    return {"df": df, "model_dir": model_dir, "manifest": manifest}


# --- the manifest -------------------------------------------------------------

def test_specialist_manifest_covers_one_cell(specialist):
    m = specialist["manifest"]
    assert list(m["cells"]) == ["hepa"]
    assert m["specialist"] is True
    # the hepa model is still fitted only on measured rows, as in the main task
    assert m["cells"]["hepa"]["n_rows_dropped_unmeasured"] == 7


def test_full_manifest_is_not_marked_specialist(full):
    assert full["manifest"]["specialist"] is False
    assert sorted(full["manifest"]["cells"]) == sorted(CELL_TYPES)


def test_specialist_has_no_ensemble_or_common_component(specialist):
    """Both describe relations BETWEEN cell types; with one cell there are none."""
    assert specialist["manifest"]["ensemble"] is None
    assert specialist["manifest"]["common_head"] is None
    assert not (specialist["model_dir"] / "model_pooled.joblib").exists()
    assert not list(specialist["model_dir"].glob("model_head_*.joblib"))


# --- the output ---------------------------------------------------------------

def test_specialist_writes_only_its_own_rel_column(specialist, tmp_path):
    src = _write_input(tmp_path / "bench.csv", specialist["df"], n=12)
    out = run(src, tmp_path / "sub.csv", model_dir=specialist["model_dir"],
              verbose=False)
    assert list(out.columns) == ["guid", "sequence", "rel_hepa"]
    assert len(out) == 12
    assert (out["rel_hepa"] > 0).all() and np.isfinite(out["rel_hepa"]).all()


def test_specialist_matches_the_full_pipeline_on_that_cell(full, specialist, tmp_path):
    """Per-cell models are independent, so the specialist must reproduce the
    full run's numbers for its own cell -- not merely come close.

    CHANGED from the bonus commit: the comparison is against --separate-only.
    The main pipeline's default output now also carries the pooled model and the
    shared cross-cell component, neither of which a specialist has, so matching
    the default would be matching a different predictor.
    """
    from inference import run as run_main

    src = _write_input(tmp_path / "bench.csv", full["df"], n=20)
    sep = run_main(src, tmp_path / "sep.csv", model_dir=full["model_dir"],
                   use_ensemble=False, verbose=False)
    spec = run(src, tmp_path / "spec.csv", model_dir=specialist["model_dir"],
               verbose=False)

    merged = sep[["guid", "rel_hepa"]].merge(spec[["guid", "rel_hepa"]], on="guid",
                                             suffixes=("_full", "_spec"))
    assert len(merged) == 20
    assert np.allclose(merged["rel_hepa_full"], merged["rel_hepa_spec"],
                       rtol=0, atol=0)


def test_specialist_differs_from_the_full_default_output(full, specialist, tmp_path):
    """The main submission is NOT the specialist: the extra components move it."""
    from inference import run as run_main

    src = _write_input(tmp_path / "bench.csv", full["df"], n=20)
    default = run_main(src, tmp_path / "def.csv", model_dir=full["model_dir"],
                       verbose=False)
    spec = run(src, tmp_path / "spec.csv", model_dir=specialist["model_dir"],
               verbose=False)
    merged = default[["guid", "rel_hepa"]].merge(spec[["guid", "rel_hepa"]],
                                                 on="guid", suffixes=("_d", "_s"))
    assert not np.allclose(merged["rel_hepa_d"], merged["rel_hepa_s"])


# --- training-side validation -------------------------------------------------

def test_unknown_cell_type_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown cell type"):
        train_final(_synthetic_train(), groups=["kmer"], ks=TINY_KS,
                    model_dir=tmp_path / "m", cells=["liver"], verbose=False)


def test_empty_cell_list_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no cell types"):
        train_final(_synthetic_train(), groups=["kmer"], ks=TINY_KS,
                    model_dir=tmp_path / "m", cells=[], verbose=False)


# --- loading ------------------------------------------------------------------

def test_manifest_naming_an_unknown_cell_is_refused(specialist, tmp_path):
    m = dict(specialist["manifest"])
    m["cells"] = {"liver": {"model_file": "model_liver.joblib"}}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="not in"):
        load_specialist_models(load_manifest(tmp_path), tmp_path)


def test_main_inference_refuses_a_specialist_directory(specialist, tmp_path):
    """The main path must not silently predict two thirds of a submission."""
    from inference import load_models as load_main

    with pytest.raises(ValueError, match="inference_bonus.py"):
        load_main(specialist["manifest"], specialist["model_dir"])


def test_submission_cols_keeps_the_leaflet_order():
    assert submission_cols(CELL_TYPES) == SUBMISSION_COLS
    assert submission_cols(["hepa"]) == ["guid", "sequence", "rel_hepa"]
    # order follows the leaflet, not the order the cells were handed in
    assert submission_cols(["hepa", "mtubes"]) == \
        ["guid", "sequence", "rel_mtubes", "rel_hepa"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_require_specialist_refuses_a_full_model_directory(full, specialist, tmp_path):
    """Guards against pointing the bonus script at models/ by mistake."""
    with pytest.raises(ValueError, match="require-specialist"):
        load_specialist_models(full["manifest"], full["model_dir"],
                               require_specialist=True)
    # a real specialist is still accepted
    models = load_specialist_models(specialist["manifest"], specialist["model_dir"],
                                    require_specialist=True)
    assert set(models) == {"hepa"}


def test_require_specialist_is_off_by_default(full, tmp_path):
    """Without the flag a full directory is still allowed, as before."""
    src = _write_input(tmp_path / "b.csv", full["df"], n=6)
    out = run(src, tmp_path / "o.csv", model_dir=full["model_dir"], verbose=False)
    assert list(out.columns) == ["guid", "sequence",
                                 "rel_mtubes", "rel_tcell", "rel_hepa"]
    with pytest.raises(ValueError, match="require-specialist"):
        run(src, tmp_path / "o2.csv", model_dir=full["model_dir"],
            require_specialist=True, verbose=False)
