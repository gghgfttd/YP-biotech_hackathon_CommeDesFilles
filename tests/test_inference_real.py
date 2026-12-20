"""End-to-end invariance checks on the REAL training table and the REAL models/.

The synthetic fixtures in test_inference.py prove the algebra on 60 rows. This
file proves it where it has to hold: 1686 real sequences, the actual weights in
models/, the whole inference path from CSV to ratios.

Block 4 is checked with STRICT equality. That is legitimate here and would not
be on a degenerate fixture: block 4 is a rank statistic on y_c - y_c', adding or
affinely scaling leaves the ranking identical in exact arithmetic, and the only
way floating point could disturb it is by breaking a tie. The real models emit
essentially no ties (verified below), so the ranking is reproduced exactly.

Everything here is skipped when models/ has not been trained, so the suite still
runs on a fresh clone.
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
from inference import build_matrix, load_manifest, load_models
from src.config import CELL_TYPES, TARGETS, TRAIN_TSV
from src.cv import load_train
from src.features import build_features
from src.metrics import score

MODELS = ROOT / "models"

pytestmark = pytest.mark.skipif(
    not (MODELS / "manifest.json").exists() or not TRAIN_TSV.exists(),
    reason="needs a trained models/ directory and the real training table; "
           "run `python train_final.py` first",
)


@pytest.fixture(scope="module")
def real():
    df = load_train()
    manifest = load_manifest(MODELS)
    models = load_models(manifest, MODELS)
    X = build_features(df["sequence"], groups=manifest["feature_config"]["groups"],
                       ks=tuple(manifest["feature_config"]["ks"]))
    return {"df": df, "manifest": manifest, "models": models, "X": X}


def _variant(real, *, common: bool, calibration: bool) -> pd.DataFrame:
    """predict_log2 with the chosen components switched off in the manifest."""
    m = json.loads(json.dumps(real["manifest"]))
    if not common:
        m["common_head"] = None
    if not calibration:
        m["calibration"] = None
    return inference.predict_log2(real["X"], real["models"], m, verbose=False)


def test_the_real_models_emit_no_ties(real):
    """The premise under every strict-equality check below."""
    full = _variant(real, common=True, calibration=True)
    n = len(full)
    for cell in CELL_TYPES:
        assert full[f"log2_{cell}"].nunique() == n, f"{cell} has tied predictions"
    for a, b in [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]:
        delta = full[f"log2_{a}"] - full[f"log2_{b}"]
        assert delta.nunique() == n, f"{a}-{b} differences are tied"


def test_common_component_leaves_block4_exactly_unchanged(real):
    base = _variant(real, common=False, calibration=False)
    with_common = _variant(real, common=True, calibration=False)
    truth = real["df"][list(TARGETS)]

    s0, s1 = score(truth, base, verbose=False), score(truth, with_common, verbose=False)
    assert not np.allclose(base.to_numpy(), with_common.to_numpy())
    assert s1["block4_discrimination"] == s0["block4_discrimination"]
    assert s1["block4_pairs"] == s0["block4_pairs"]


def test_calibration_leaves_blocks_1_2_and_4_exactly_unchanged(real):
    """The mandatory check: a shared positive slope moves only block 3."""
    before = _variant(real, common=True, calibration=False)
    after = _variant(real, common=True, calibration=True)
    truth = real["df"][list(TARGETS)]

    assert not np.allclose(before.to_numpy(), after.to_numpy()), \
        "the calibration must actually change the predictions"

    s0, s1 = score(truth, before, verbose=False), score(truth, after, verbose=False)
    assert s1["block1_accuracy"] == s0["block1_accuracy"]
    assert s1["block2_rank"] == s0["block2_rank"]
    assert s1["block4_discrimination"] == s0["block4_discrimination"]   # strict
    assert s1["block4_pairs"] == s0["block4_pairs"]
    for cell in CELL_TYPES:
        assert s1["per_cell"][cell]["auprc"] == s0["per_cell"][cell]["auprc"]
        assert (s1["per_cell"][cell]["spearman"]
                == s0["per_cell"][cell]["spearman"]) or (
            np.isnan(s1["per_cell"][cell]["spearman"])
            and np.isnan(s0["per_cell"][cell]["spearman"]))


def test_calibration_lowers_rmse_on_the_actives(real):
    """It has to earn its place: block 3 is the only thing it may improve.

    The evidence is the OUT-OF-FOLD measurement recorded by train_final.py, not
    a fresh in-sample one. On the training rows the final models are heavily
    over-fitted -- their in-sample RMSE on the mtubes actives is about 0.21
    against 1.91 out of fold -- so an in-sample check would show the calibration
    making things worse, for the same reason a slope fitted for unseen data is
    wrong for data the model has memorised. The benchmark is unseen, so the
    out-of-fold regime is the one that matters.
    """
    cal = real["manifest"]["calibration"]
    for cell in CELL_TYPES:
        d = cal["per_cell"][cell]
        assert d["rmse_after"] < d["rmse_before"], (
            f"{cell}: {d['rmse_before']:.3f} -> {d['rmse_after']:.3f}")
        # and the calibrated error is at or below the constant-predictor bar
        assert d["rmse_after"] <= d["r_hi_local"] * 1.05


def test_in_sample_is_the_wrong_place_to_judge_the_calibration(real):
    """Guards the reasoning above, so nobody 'fixes' the check back.

    Documents the measured fact: on memorised rows the calibration raises RMSE.
    If this ever stops being true the premise has changed and the note above
    needs rewriting.
    """
    before = _variant(real, common=True, calibration=False)
    after = _variant(real, common=True, calibration=True)
    df = real["df"]

    target = "log2_mtubes"
    rows = (df[target] > 0).fillna(False).to_numpy()
    y = df.loc[rows, target].to_numpy(dtype=float)
    r_in = float(np.sqrt(np.mean((before.loc[rows, target].to_numpy() - y) ** 2)))
    r_oof = real["manifest"]["calibration"]["per_cell"]["mtubes"]["rmse_before"]

    assert r_in < 0.5 * r_oof, (
        f"in-sample RMSE {r_in:.3f} is no longer far below the out-of-fold "
        f"{r_oof:.3f}; the over-fitting premise has changed")
    r_in_after = float(np.sqrt(np.mean((after.loc[rows, target].to_numpy() - y) ** 2)))
    assert r_in_after > r_in


def test_full_output_is_a_valid_submission(real, tmp_path):
    src = tmp_path / "train_as_input.csv"
    real["df"].reset_index()[["guid", "sequence"]].to_csv(src, index=False)

    out = inference.run(src, tmp_path / "sub.csv", model_dir=MODELS, verbose=False)
    assert list(out.columns) == ["guid", "sequence",
                                 "rel_mtubes", "rel_tcell", "rel_hepa"]
    assert len(out) == len(real["df"])
    values = out[[f"rel_{c}" for c in CELL_TYPES]].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert (values > 0).all()


def test_separate_only_is_exactly_the_per_cell_models(real):
    only = inference.predict_log2(real["X"], real["models"], real["manifest"],
                                  use_ensemble=False, verbose=False)
    values = real["X"].to_numpy(dtype=float)
    for cell in CELL_TYPES:
        np.testing.assert_array_equal(
            only[f"log2_{cell}"].to_numpy(),
            real["models"]["separate"][cell].predict(values))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
