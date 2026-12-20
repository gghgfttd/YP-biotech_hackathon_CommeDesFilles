"""Tests for src.models: reachable_total, seeded folds, repeated CV, OOF files.

Runs standalone (`python tests/test_models.py`) and under pytest.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ID_COL, RANDOM_STATE, TARGETS
from src.cv import CV_GROUP_COL, MedianBaseline, folds_path, make_folds
from src.metrics import MAX_SCORE, score
from src.models import BLOCK_COLS, reachable_total, run_experiment, run_repeated, save_oof

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cv import make_synthetic


# ------------------------------------------------------------ reachable_total

def test_reachable_total_counts_block4_pairs():
    """Block 4 is one 21-point term over three pairs, so it scales with pairs."""
    assert reachable_total(["log2_mtubes"]) == 18.0
    assert reachable_total(["log2_mtubes", "log2_tcell"]) == 43.0
    assert reachable_total(["log2_mtubes", "log2_hepa"]) == 43.0
    assert reachable_total(["log2_tcell", "log2_hepa"]) == 43.0
    assert reachable_total(TARGETS) == MAX_SCORE == 75.0
    # bare cell names accepted too
    assert reachable_total(["mtubes", "tcell"]) == 43.0
    print("  ok: reachable_total = 18 / 43 / 75 for 1 / 2 / 3 cell types")


def test_reachable_total_matches_a_perfect_prediction():
    """The ceiling must equal what a perfect prediction actually scores."""
    rng = np.random.default_rng(0)
    n = 300
    truth = pd.DataFrame({t: rng.normal(size=n) for t in TARGETS},
                         index=[f"g{i:05d}" for i in range(n)])
    for keep in (TARGETS[:1], TARGETS[:2], TARGETS):
        perfect = truth[keep].reindex(columns=TARGETS)   # NaN where not predicted
        got = score(truth, perfect)["total"]
        want = reachable_total(keep)
        assert abs(got - want) < 1e-9, (keep, got, want)
    print("  ok: a perfect prediction scores exactly reachable_total in all three cases")


# ------------------------------------------------------------ seeded folds

def test_default_seed_keeps_the_original_folds_file():
    """seed == RANDOM_STATE must still resolve to the committed folds.csv."""
    path = folds_path(RANDOM_STATE)
    assert path.name == "folds.csv", path
    assert folds_path(1).name == "folds_seed1.csv"
    assert folds_path(7).name == "folds_seed7.csv"
    print(f"  ok: default seed -> {path.name}; other seeds -> folds_seed{{N}}.csv")


def test_different_seeds_give_different_folds():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        a = make_folds(df, folds_csv=Path(tmp) / "a.csv", seed=42)
        b = make_folds(df, folds_csv=Path(tmp) / "b.csv", seed=1)
    assert not a["fold"].equals(b["fold"]), "two seeds produced the same split"

    # ... but each is still a valid grouped split
    for frame, seed in ((a, 42), (b, 1)):
        per_cluster = frame.groupby(CV_GROUP_COL)["fold"].nunique()
        assert (per_cluster == 1).all(), f"seed {seed} split a cluster across folds"
    print("  ok: seeds 42 and 1 differ, and both keep every cluster inside one fold")


def test_same_seed_is_reproducible():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        a = make_folds(df, folds_csv=Path(tmp) / "a.csv", seed=3)
        b = make_folds(df, folds_csv=Path(tmp) / "b.csv", seed=3)
    assert a["fold"].equals(b["fold"])
    print("  ok: the same seed reproduces the same folds")


# ------------------------------------------------------------ repeated CV

def test_run_repeated_records_rows_and_a_mean():
    df = make_synthetic()
    feats = pd.DataFrame({"f0": np.arange(len(df), dtype=float)}, index=df.index)
    seeds = (42, 1, 2)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res = run_repeated("rep", MedianBaseline, feats, df, seeds=seeds,
                           experiments_csv=tmp / "e.csv", oof_dir=tmp / "oof",
                           folds_dir=tmp, verbose=False)
        table = pd.read_csv(tmp / "e.csv")

    assert len(res["per_seed"]) == len(seeds)
    # one row per seed plus one summary row
    assert len(table) == len(seeds) + 1, table[["name", "seed"]]
    assert set(table["seed"].astype(str)) == {"42", "1", "2", "mean"}

    summary = table[table["seed"].astype(str) == "mean"].iloc[0]
    per_seed = table[table["seed"].astype(str) != "mean"]
    assert abs(summary["total"] - per_seed["total"].mean()) < 1e-9
    assert abs(summary["std_total"] - per_seed["total"].std(ddof=1)) < 1e-9
    assert summary["n_seeds"] == len(seeds)

    for key in BLOCK_COLS:
        assert key in res["mean"] and key in res["std"]
    print(f"  ok: {len(seeds)} seed rows + 1 mean row; mean and std_total match "
          "the per-seed values")


def test_run_repeated_std_is_zero_for_one_seed():
    df = make_synthetic()
    feats = pd.DataFrame({"f0": np.ones(len(df))}, index=df.index)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res = run_repeated("one", MedianBaseline, feats, df, seeds=(42,),
                           experiments_csv=tmp / "e.csv", oof_dir=tmp / "oof",
                           folds_dir=tmp, verbose=False)
    assert res["std"]["total"] == 0.0
    print("  ok: a single seed gives std 0 rather than NaN")


# ------------------------------------------------------------ OOF files

def test_oof_files_are_written_with_guid_index():
    df = make_synthetic()
    feats = pd.DataFrame({"f0": np.arange(len(df), dtype=float)}, index=df.index)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res = run_repeated("oofname", MedianBaseline, feats, df, seeds=(42, 1),
                           experiments_csv=tmp / "e.csv", oof_dir=tmp / "oof",
                           folds_dir=tmp, verbose=False)
        files = sorted(p.name for p in (tmp / "oof").glob("*.csv"))
        assert files == ["oofname_seed1.csv", "oofname_seed42.csv"], files

        back = pd.read_csv(tmp / "oof" / "oofname_seed42.csv", index_col=0)
        assert back.index.name == ID_COL, back.index.name
        assert list(back.columns) == list(TARGETS), back.columns
        assert back.index.equals(df.index)
        # NaN targets stayed NaN on disk
        assert back["log2_hepa"].isna().sum() == int(df["log2_hepa"].isna().sum())
        np.testing.assert_allclose(
            back["log2_mtubes"].to_numpy(),
            res["per_seed"][0]["_oof"]["log2_mtubes"].to_numpy(),
        )
    print("  ok: OOF written per seed, guid-indexed, NaN preserved, values match")


def test_save_oof_roundtrip():
    idx = pd.Index([f"g{i:05d}" for i in range(10)], name=ID_COL)
    oof = pd.DataFrame({t: np.arange(10, dtype=float) for t in TARGETS}, index=idx)
    with tempfile.TemporaryDirectory() as tmp:
        path = save_oof(oof, "demo", 7, oof_dir=Path(tmp))
        assert path.name == "demo_seed7.csv"
        back = pd.read_csv(path, index_col=0)
    pd.testing.assert_frame_equal(oof, back)
    print("  ok: save_oof round-trips exactly")


def test_run_experiment_records_seed_column():
    df = make_synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folded = make_folds(df, folds_csv=tmp / "f.csv", seed=5)
        feats = pd.DataFrame({"f0": np.ones(len(folded))}, index=folded.index)
        run_experiment("seeded", MedianBaseline, feats, folded, seed=5,
                       experiments_csv=tmp / "e.csv", oof_dir=tmp / "oof",
                       verbose=False)
        table = pd.read_csv(tmp / "e.csv")
    assert table["seed"].iloc[0] == 5
    print("  ok: run_experiment records the seed it was told")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(f"{fn.__name__} ...")
        fn()
    print(f"\nall {len(tests)} tests passed")


# ------------------------------------------------------------ sample weights

def test_active_weights_follow_the_leaflet_definition():
    """w on measured log2 > 0, 1.0 everywhere else, computed per cell type."""
    from src.models import active_weights

    df = make_synthetic(seed=5)
    w = active_weights(df, 3.0)

    assert set(w) == set(TARGETS)
    for target in TARGETS:
        series = w[target]
        assert series.index.equals(df.index)
        active = (df[target] > 0).fillna(False)
        assert set(series.unique()) <= {1.0, 3.0}
        assert (series[active] == 3.0).all()
        assert (series[~active] == 1.0).all()
        # a NaN target is never "active" and never carries the raised weight
        unmeasured = df[target].isna()
        if unmeasured.any():
            assert (series[unmeasured] == 1.0).all()

    # the three cell types disagree about which rows are active
    pairs = [(a, b) for a in TARGETS for b in TARGETS if a < b]
    assert any(not w[a].equals(w[b]) for a, b in pairs)
    print("  ok: active_weights marks exactly the measured actives, per cell type")


def test_active_weights_rejects_non_positive_w():
    from src.models import active_weights

    df = make_synthetic(seed=5)
    for bad in (0.0, -2.0):
        try:
            active_weights(df, bad)
        except ValueError as e:
            assert "positive" in str(e)
        else:
            raise AssertionError(f"w={bad} was accepted")
    print("  ok: w <= 0 rejected")


def test_w_equal_one_reproduces_the_unweighted_fit():
    """All-ones weights must not move a single prediction."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    from src.cv import cross_validate
    from src.models import active_weights

    df = make_synthetic(seed=2)
    with tempfile.TemporaryDirectory() as tmp:
        folded = make_folds(df, folds_csv=Path(tmp) / "folds.csv")
    rng = np.random.default_rng(0)
    feats = pd.DataFrame(
        {f"f{j}": rng.normal(size=len(folded)) for j in range(6)}, index=folded.index
    )

    def factory():
        return HistGradientBoostingRegressor(max_iter=12, random_state=0,
                                             early_stopping=False)

    plain = cross_validate(factory, feats, folded, targets=TARGETS, verbose=False)
    ones = cross_validate(factory, feats, folded, targets=TARGETS,
                          sample_weight=active_weights(folded, 1.0), verbose=False)
    pd.testing.assert_frame_equal(plain, ones)
    print("  ok: w = 1 reproduces the unweighted out-of-fold predictions exactly")


def test_run_experiment_records_the_extra_column():
    """`extra` must land in experiments.csv next to the score it produced."""
    from src.models import active_weights

    class WeightedMean:
        """Weighted mean of the training fold; accepts sample_weight."""

        def fit(self, X, y, sample_weight=None):
            self.value_ = float(np.average(y, weights=sample_weight))
            return self

        def predict(self, X):
            return np.full(len(X), self.value_, dtype=float)

    df = make_synthetic(seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folded = make_folds(df, folds_csv=tmp / "folds.csv")
        feats = pd.DataFrame({"f0": np.zeros(len(folded))}, index=folded.index)
        csv = tmp / "experiments.csv"

        run_experiment("weighted", WeightedMean, feats, folded,
                       experiments_csv=csv, oof_dir=tmp / "oof",
                       sample_weight=active_weights(folded, 4.0),
                       extra={"w_active": 4.0}, verbose=False)
        run_experiment("control", MedianBaseline, feats, folded,
                       experiments_csv=csv, oof_dir=tmp / "oof",
                       extra={"w_active": 1.0}, verbose=False)

        table = pd.read_csv(csv)
        assert "w_active" in table.columns
        assert list(table["w_active"]) == [4.0, 1.0]
        assert list(table["name"]) == ["weighted", "control"]
    print("  ok: the w column is recorded in experiments.csv")


# ------------------------------------------------------------ gated construction

def test_classifier_shares_make_gbm_hyperparameters():
    """The honest-comparison requirement: same knobs as the regressor."""
    from src.models import make_gbm, make_gbm_classifier

    clf = make_gbm_classifier()
    reg = make_gbm()
    assert {k: v for k, v in clf.params.items() if k != "threshold"} == reg.params
    assert clf.params["threshold"] == 0.0
    print("  ok: classifier and regressor share every hyper-parameter")


def test_activity_probability_binarises_and_returns_probabilities():
    from src.models import make_gbm_classifier

    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 4))
    # log2 target, not a label: the wrapper must binarise it itself
    y = X[:, 0] * 2.0 + rng.normal(scale=0.3, size=n)

    model = make_gbm_classifier(max_iter=10, max_leaf_nodes=4)()
    model.fit(X, y)
    p = model.predict(X)

    assert p.shape == (n,)
    assert ((p >= 0) & (p <= 1)).all(), "predict must return probabilities"
    assert not set(np.unique(p)) <= {0.0, 1.0}, "hard labels would lose the ordering"
    # the probability must track the label it was given
    labels = y > 0
    assert p[labels].mean() > p[~labels].mean()
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], p)
    print("  ok: ActivityProbability binarises log2 > 0 and returns P(active)")


def test_activity_probability_survives_a_single_class_fold():
    from src.models import make_gbm_classifier

    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = np.full(40, -2.0)              # nothing is active
    model = make_gbm_classifier(max_iter=5)()
    model.fit(X, y)
    p = model.predict(X)
    assert (p == 0.0).all(), "a fold with no actives must predict P(active) = 0"
    print("  ok: single-class fold handled without raising")


def test_record_experiment_matches_run_experiment():
    """The refactor must leave run_experiment's row byte-for-byte reproducible."""
    from src.cv import cross_validate
    from src.models import record_experiment

    df = make_synthetic(seed=7)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folded = make_folds(df, folds_csv=tmp / "folds.csv")
        feats = pd.DataFrame({"f0": np.zeros(len(folded))}, index=folded.index)

        a = run_experiment("viacv", MedianBaseline, feats, folded,
                           experiments_csv=tmp / "a.csv", oof_dir=tmp / "oof",
                           verbose=False)
        oof = cross_validate(MedianBaseline, feats, folded, verbose=False)
        b = record_experiment("viaoof", oof, folded, n_features=1,
                              experiments_csv=tmp / "b.csv", oof_dir=tmp / "oof",
                              verbose=False)

        for key in BLOCK_COLS + ["mtubes_spearman", "hepa_rmse", "block4_rho_bar"]:
            assert (a[key] == b[key]) or (np.isnan(a[key]) and np.isnan(b[key])), key
        assert list(pd.read_csv(tmp / "a.csv").columns) == \
               list(pd.read_csv(tmp / "b.csv").columns)
    print("  ok: scoring an existing OOF frame reproduces run_experiment's row")


def test_record_experiment_writes_the_lambda_column():
    from src.cv import cross_validate
    from src.models import record_experiment

    df = make_synthetic(seed=8)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folded = make_folds(df, folds_csv=tmp / "folds.csv")
        feats = pd.DataFrame({"f0": np.zeros(len(folded))}, index=folded.index)
        oof = cross_validate(MedianBaseline, feats, folded, verbose=False)
        csv = tmp / "exp.csv"

        for lam in (0.0, 2.0):
            record_experiment(f"gated_l{lam}", oof, folded, n_features=1,
                              experiments_csv=csv, oof_dir=tmp / "oof",
                              extra={"lambda_gate": lam}, verbose=False)

        table = pd.read_csv(csv)
        assert list(table["lambda_gate"]) == [0.0, 2.0]
    print("  ok: lambda_gate recorded in experiments.csv without refitting")
