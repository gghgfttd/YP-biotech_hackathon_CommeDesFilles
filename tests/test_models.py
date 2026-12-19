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
