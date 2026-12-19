"""Tests for src.metrics, the leaflet scoring implementation.

Runs standalone (`python tests/test_metrics.py`) and under pytest.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ID_COL, TARGETS
from src.metrics import (
    MAX_SCORE,
    MIN_SPEARMAN_N,
    R_HI,
    R_LO,
    KAPPA,
    clip01,
    score,
    score_by_family,
)


def make_truth(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Truth frame with a realistic mix of actives and inactives per cell type."""
    rng = np.random.default_rng(seed)
    out = {}
    for t, frac_active in zip(TARGETS, (0.12, 0.18, 0.56)):
        n_act = int(n * frac_active)
        vals = np.concatenate([
            rng.uniform(0.05, 3.0, size=n_act),        # actives: log2 > 0
            rng.uniform(-6.0, -0.05, size=n - n_act),  # inactives
        ])
        rng.shuffle(vals)
        out[t] = vals
    idx = pd.Index([f"g{i:05d}" for i in range(n)], name=ID_COL)
    df = pd.DataFrame(out, index=idx)
    df.loc[df.index[:20], "log2_hepa"] = np.nan   # mirror the unmeasured hepa rows
    return df


def test_constants_match_leaflet():
    assert round(R_LO, 4) == 0.1247
    assert R_HI == {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
    assert KAPPA == {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}
    assert MAX_SCORE == 75.0
    print("  ok: R_lo, R_hi, kappa and the 75-point total match the leaflet")


def test_perfect_prediction_scores_max():
    truth = make_truth()
    res = score(truth, truth)
    assert abs(res["total"] - MAX_SCORE) < 1e-9, res["total"]
    assert abs(res["block1_accuracy"] - 21.0) < 1e-9
    assert abs(res["block2_rank"] - 18.0) < 1e-9
    assert abs(res["block3_magnitude"] - 15.0) < 1e-9
    assert abs(res["block4_discrimination"] - 21.0) < 1e-9
    print(f"  ok: perfect prediction scores {res['total']:.2f}/{MAX_SCORE:.0f}, "
          "all four blocks full")


def test_constant_prediction_scores_zero_on_block1():
    """A constant carries no ranking information, so block 1 must be exactly 0."""
    truth = make_truth()
    for const in (0.0, KAPPA["mtubes"], -3.0, 100.0):
        pred = pd.DataFrame({t: np.full(len(truth), const) for t in TARGETS},
                            index=truth.index)
        res = score(truth, pred)
        assert res["block1_accuracy"] == 0.0, (const, res["block1_accuracy"])
        # a constant also has no variance, so blocks 2 and 4 are undefined -> 0
        assert res["block2_rank"] == 0.0
        assert res["block4_discrimination"] == 0.0
        for cell in R_HI:
            assert np.isnan(res["per_cell"][cell]["spearman"])
    print("  ok: constant predictions score 0 on block 1 (and 2 and 4) for every constant")


def test_shuffled_prediction_scores_near_zero():
    truth = make_truth()
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(truth))
    # same guids, but each guid gets another row's VALUES
    pred = pd.DataFrame(truth.to_numpy()[perm], index=truth.index,
                        columns=truth.columns)

    res = score(truth, pred)
    assert res["total"] < 0.05 * MAX_SCORE, f"shuffled scored {res['total']:.2f}"
    print(f"  ok: shuffled prediction scores {res['total']:.2f}/{MAX_SCORE:.0f} "
          f"(< 5 % of the maximum)")


def test_inverted_prediction_floors_at_zero():
    """clip(.,0,1) must stop a negatively correlated prediction scoring below 0."""
    truth = make_truth()
    res = score(truth, -truth)
    assert res["total"] == 0.0, res["total"]
    for key in ("block1_accuracy", "block2_rank", "block3_magnitude",
                "block4_discrimination"):
        assert res[key] >= 0.0, (key, res[key])
    print("  ok: anti-correlated prediction floors at 0.00, never negative")


def test_spearman_needs_min_n_actives():
    """Fewer than MIN_SPEARMAN_N actives -> NaN rho, 0 points, no misleading number."""
    n_act = MIN_SPEARMAN_N - 5
    vals = np.concatenate([np.linspace(0.1, 2.0, n_act), -np.ones(60)])
    truth = pd.DataFrame({t: vals for t in TARGETS})
    res = score(truth, truth)       # a PERFECT prediction, yet too few actives
    for cell in R_HI:
        assert np.isnan(res["per_cell"][cell]["spearman"]), cell
        assert res["per_cell"][cell]["block2"] == 0.0, cell
    assert res["block2_rank"] == 0.0

    # one more active than the threshold -> defined again
    vals2 = np.concatenate([np.linspace(0.1, 2.0, MIN_SPEARMAN_N + 1), -np.ones(60)])
    truth2 = pd.DataFrame({t: vals2 for t in TARGETS})
    res2 = score(truth2, truth2)
    for cell in R_HI:
        assert not np.isnan(res2["per_cell"][cell]["spearman"]), cell
    print(f"  ok: rho is NaN below {MIN_SPEARMAN_N} actives and defined at "
          f"{MIN_SPEARMAN_N + 1}, scoring 0 in between")


def test_clip01_maps_nan_to_zero():
    assert clip01(np.nan) == 0.0
    assert clip01(None) == 0.0
    assert clip01(np.inf) == 0.0
    assert clip01(-5.0) == 0.0
    assert clip01(2.0) == 1.0
    assert clip01(0.37) == 0.37
    print("  ok: clip01 maps NaN/None/inf and negatives to 0, caps at 1")


def test_nan_targets_are_masked_not_imputed():
    truth = make_truth()
    pred = truth.fillna(0.0)                 # predictions exist everywhere
    res = score(truth, pred)
    hepa = res["per_cell"]["hepa"]
    assert hepa["n_masked"] == 20, hepa
    assert hepa["n_scored"] == len(truth) - 20
    assert res["per_cell"]["mtubes"]["n_scored"] == len(truth)
    print(f"  ok: {hepa['n_masked']} unmeasured hepa rows masked out, "
          f"mtubes/tcell unaffected")


def test_score_by_family_rejects_foreign_guids():
    truth = make_truth()
    pred = truth.copy()
    fam = pd.Series(["Picornaviridae"] * len(truth),
                    index=[f"z{i:05d}" for i in range(len(truth))])
    try:
        score_by_family(truth, pred, fam)
    except ValueError as exc:
        assert "guid" in str(exc).lower(), str(exc)
        print("  ok: score_by_family rejects a family Series with foreign guids")
        return
    raise AssertionError("misaligned family index passed unnoticed")


def test_score_by_family_splits_rows():
    truth = make_truth()
    fam = pd.Series(["Picornaviridae"] * 150 + ["Other"] * (len(truth) - 150),
                    index=truth.index)
    res = score_by_family(truth, truth, fam)
    assert res["n"]["overall"] == len(truth)
    assert res["n"]["Picornaviridae"] == 150
    assert res["n"]["other"] == len(truth) - 150
    assert abs(res["overall"]["total"] - MAX_SCORE) < 1e-9
    print(f"  ok: family split is {res['n']['Picornaviridae']} / {res['n']['other']}, "
          "overall still perfect")


def test_score_realigns_shuffled_prediction_by_guid():
    """Row order is not meaningful: a reordered y_pred must score identically."""
    truth = make_truth()
    pred = truth.copy()
    shuffled = pred.sample(frac=1.0, random_state=11)
    assert not shuffled.index.equals(pred.index), "test should actually reorder"

    a = score(truth, pred)
    b = score(truth, shuffled)
    assert a["total"] == b["total"], (a["total"], b["total"])
    assert abs(b["total"] - MAX_SCORE) < 1e-9
    print(f"  ok: reordered y_pred scores identically ({b['total']:.2f}/75)")


def test_score_rejects_different_guid_sets():
    truth = make_truth()
    missing = truth.iloc[:-4]
    try:
        score(truth, missing)
    except ValueError as exc:
        assert "guid" in str(exc).lower() and "4" in str(exc), str(exc)
    else:
        raise AssertionError("score accepted y_pred with missing guids")

    foreign = truth.copy()
    foreign.index = [f"q{i:05d}" for i in range(len(foreign))]
    try:
        score(truth, foreign)
    except ValueError as exc:
        assert "guid" in str(exc).lower()
        print("  ok: score rejects missing and foreign guids")
        return
    raise AssertionError("score accepted a foreign guid set")


def test_score_by_family_realigns_family_by_guid():
    truth = make_truth()
    fam = pd.Series(["Picornaviridae"] * 150 + ["Other"] * (len(truth) - 150),
                    index=truth.index)
    a = score_by_family(truth, truth, fam)
    b = score_by_family(truth, truth, fam.sample(frac=1.0, random_state=3))
    assert a["n"] == b["n"], (a["n"], b["n"])
    assert a["overall"]["total"] == b["overall"]["total"]
    print(f"  ok: reordered family Series gives the same split {a['n']}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(f"{fn.__name__} ...")
        fn()
    print(f"\nall {len(tests)} tests passed")
