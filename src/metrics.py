"""Scoring for the IRES benchmark, implemented exactly as the official scoring
leaflet from the organisers (tracked in this repo as data/raw/scoring_leaflet.pdf).

All four blocks operate on log2 activities. The leaflet submits ratios r_hat and
scores log2(r_hat); working in log2 directly is equivalent (block 1 ranks by a
monotone transform, block 2 is rank based, blocks 3-4 are defined on log2).

Missing targets (the 88 rows with no hepa measurement) are masked pairwise, never
imputed: they drop out of hepa's blocks 1-3 and out of the two block-4 pairs that
involve hepa, while still counting in the (mtubes, tcell) pair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from src.config import CELL_TYPES
from src.utils import align_to_index

# --- constants ---------------------------------------------------------------
# Taken from the official scoring leaflet of the organisers (Winter Omics
# Hackathon, IRES for circRNA; Yuria-Pharm), "Constants" section, quoted verbatim:
#
#     R_lo = (1/ln2) * sqrt(ln(1 + (0.15/sqrt(3))^2)) = 0.1247
#
#     cell type   submission column   R_hi_c    kappa_c
#     mtubes      rel_mtubes          0.4911    0.8518
#     tcell       rel_tcell           0.6976    1.0658
#     hepa        rel_hepa            0.3858    0.6422
#
# kappa_c reproduces exactly as the mean log2 activity of the training actives,
# which is how the leaflet defines it. R_hi_c is a benchmark quantity and is not
# recomputable from the training split.

# assay floor: 15 % RSD over n = 3 replicates, expressed as a log2 standard
# deviation. The same for every cell type.
R_LO: float = float(np.sqrt(np.log(1.0 + (0.15 / np.sqrt(3.0)) ** 2)) / np.log(2.0))

# log2 RMSE on the benchmark actives of the constant predictor y_hat = kappa_c.
R_HI: dict[str, float] = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}

# mean log2 activity of the TRAINING actives (recomputable from the train split).
KAPPA: dict[str, float] = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}

# block weights
W_BLOCK1_PER_CELL = 7.0    # 21 points over three cell types
W_BLOCK2_PER_CELL = 6.0    # 18 points over three cell types
W_BLOCK3_PER_CELL = 5.0    # 15 points over three cell types
W_BLOCK4_TOTAL = 21.0      # a single term, not summed over cell types

PAIRS = [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]

MAX_SCORE = (
    3 * W_BLOCK1_PER_CELL + 3 * W_BLOCK2_PER_CELL + 3 * W_BLOCK3_PER_CELL + W_BLOCK4_TOTAL
)  # 75


def clip01(x: float) -> float:
    """clip(x, 0, 1) from the leaflet; NaN propagates as 0.0."""
    if x is None or not np.isfinite(x):
        return 0.0
    return float(min(max(x, 0.0), 1.0))


# Spearman on a handful of points is noise, not signal: with n < 10 a single
# swapped pair moves rho by ~0.1 and the value reads as though it meant something.
# Below this count the correlation is reported as NaN and, via clip01, scores 0.
MIN_SPEARMAN_N = 10


def _spearman(a: np.ndarray, b: np.ndarray, min_n: int = MIN_SPEARMAN_N) -> float:
    """Spearman rho, or NaN where it is undefined or too small to be meaningful.

    Returns NaN when there are fewer than `min_n` points, or when either side is
    constant (rho is undefined without variance). clip01() maps that NaN to 0.0,
    so an untrustworthy correlation never earns points; the reports print the
    NaN itself rather than a misleading number.
    """
    if len(a) < min_n or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def _as_arrays(y_true, y_pred, cell):
    """Column `log2_<cell>` from either a DataFrame or a dict of arrays."""
    col = f"log2_{cell}"
    yt = np.asarray(y_true[col], dtype=float)
    yp = np.asarray(y_pred[col], dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"{col}: shape mismatch {yt.shape} vs {yp.shape}")
    return yt, yp


def _aligned_pair(y_true, y_pred):
    """Coerce both sides to DataFrames and align y_pred onto y_true BY GUID.

    Raises ValueError when the two carry different guids. A plain dict or array
    has no guid index, so it is only accepted when both sides are index-free in
    the same way -- otherwise the mismatch is reported rather than guessed at.
    """
    yt = y_true if isinstance(y_true, pd.DataFrame) else pd.DataFrame(y_true)
    yp = y_pred if isinstance(y_pred, pd.DataFrame) else pd.DataFrame(y_pred)
    yp = align_to_index(yp, yt.index, "y_pred", ref_name="y_true")
    return yt, yp


def score(y_true, y_pred, verbose: bool = False) -> dict:
    """Full leaflet score for log2 predictions.

    y_true / y_pred: DataFrame (or dict) carrying log2_mtubes, log2_tcell, log2_hepa.
    y_pred is aligned onto y_true BY GUID, so a different row order is harmless
    and a different set of guids raises ValueError. Rows where y_true is NaN are
    masked out for that cell type.

    Returns a dict with the four block totals, the overall total and a per-cell
    breakdown of every intermediate quantity.
    """
    y_true, y_pred = _aligned_pair(y_true, y_pred)

    detail: dict[str, dict] = {}
    s1 = s2 = s3 = 0.0

    for cell in CELL_TYPES:
        yt, yp = _as_arrays(y_true, y_pred, cell)
        # mask: a measurement must exist, and a prediction must be usable
        ok = np.isfinite(yt) & np.isfinite(yp)
        yt_c, yp_c = yt[ok], yp[ok]

        d: dict[str, float] = {"n_scored": int(ok.sum()), "n_masked": int((~ok).sum())}

        if len(yt_c) == 0:
            detail[cell] = {**d, "pi": np.nan, "auprc": np.nan, "n_active": 0,
                            "spearman": np.nan, "rmse": np.nan,
                            "block1": 0.0, "block2": 0.0, "block3": 0.0}
            continue

        # --- block 1: AUPRC over ALL scored sequences, rescaled by base rate ---
        active = (yt_c > 0.0).astype(int)      # a_i,c : TRUE actives, from measurement
        pi = float(active.mean())
        d["pi"] = pi
        d["n_active"] = int(active.sum())

        if 0 < pi < 1:
            auprc = float(average_precision_score(active, yp_c))
            b1 = W_BLOCK1_PER_CELL * clip01((auprc - pi) / (1.0 - pi))
        else:
            auprc, b1 = np.nan, 0.0     # degenerate: one class only
        d["auprc"] = auprc
        d["block1"] = b1
        s1 += b1

        # --- blocks 2 and 3: TRUE ACTIVES ONLY ---
        act = active == 1
        yt_a, yp_a = yt_c[act], yp_c[act]

        rho = _spearman(yp_a, yt_a)
        b2 = W_BLOCK2_PER_CELL * clip01(rho)
        d["spearman"] = rho
        d["block2"] = b2
        s2 += b2

        if len(yt_a) > 0:
            rmse = float(np.sqrt(np.mean((yp_a - yt_a) ** 2)))
            r_hi = R_HI[cell]
            b3 = W_BLOCK3_PER_CELL * clip01((r_hi - rmse) / (r_hi - R_LO))
        else:
            rmse, b3 = np.nan, 0.0
        d["rmse"] = rmse
        d["block3"] = b3
        s3 += b3

        detail[cell] = d

    # --- block 4: cell-type discrimination over ALL sequences, three pairs ---
    pair_rhos: dict[str, float] = {}
    for c0, c1 in PAIRS:
        yt0, yp0 = _as_arrays(y_true, y_pred, c0)
        yt1, yp1 = _as_arrays(y_true, y_pred, c1)
        ok = np.isfinite(yt0) & np.isfinite(yt1) & np.isfinite(yp0) & np.isfinite(yp1)
        delta_true = yt0[ok] - yt1[ok]
        delta_pred = yp0[ok] - yp1[ok]
        pair_rhos[f"{c0}-{c1}"] = _spearman(delta_pred, delta_true)

    finite = [r for r in pair_rhos.values() if np.isfinite(r)]
    # the leaflet averages over the three pairs; an undefined pair contributes 0
    rho_bar = float(np.sum(finite) / len(PAIRS)) if finite else np.nan
    s4 = W_BLOCK4_TOTAL * clip01(rho_bar)

    out = {
        "block1_accuracy": s1,
        "block2_rank": s2,
        "block3_magnitude": s3,
        "block4_discrimination": s4,
        "total": s1 + s2 + s3 + s4,
        "max_total": MAX_SCORE,
        "per_cell": detail,
        "block4_pairs": pair_rhos,
        "block4_rho_bar": rho_bar,
    }
    if verbose:
        print(format_score(out))
    return out


def format_score(res: dict) -> str:
    """Readable multi-line rendering of a score() result."""
    lines = []
    lines.append(
        f"TOTAL {res['total']:6.2f} / {res['max_total']:.0f}   "
        f"[1] {res['block1_accuracy']:5.2f}/21  "
        f"[2] {res['block2_rank']:5.2f}/18  "
        f"[3] {res['block3_magnitude']:5.2f}/15  "
        f"[4] {res['block4_discrimination']:5.2f}/21"
    )
    hdr = (f"  {'cell':7} {'n':>5} {'nact':>5} {'pi':>6} {'AUPRC':>7} {'rho':>7} "
           f"{'RMSE':>7} {'Rhi':>6} {'b1':>5} {'b2':>5} {'b3':>5}")
    lines.append(hdr)
    for cell, d in res["per_cell"].items():
        lines.append(
            f"  {cell:7} {d['n_scored']:5d} {d.get('n_active', 0):5d} "
            f"{d.get('pi', np.nan):6.3f} {d.get('auprc', np.nan):7.3f} "
            f"{d.get('spearman', np.nan):7.3f} {d.get('rmse', np.nan):7.3f} "
            f"{R_HI[cell]:6.3f} {d['block1']:5.2f} {d['block2']:5.2f} {d['block3']:5.2f}"
        )
    pairs = "  ".join(f"{k}={v:.3f}" for k, v in res["block4_pairs"].items())
    lines.append(f"  block4 pairs: {pairs}   rho_bar={res['block4_rho_bar']:.3f}")
    return "\n".join(lines)


def score_by_family(y_true, y_pred, family: pd.Series, target_family: str = "Picornaviridae") -> dict:
    """score() computed separately inside `target_family` and on everything else.

    EDA block 5: Picornaviridae is the only family with meaningful mtubes/tcell
    activity, so a single pooled number hides which regime the model is fitting.
    `family` is used to slice the evaluation only -- never as a model feature.
    """
    yt, yp = _aligned_pair(y_true, y_pred)
    fam = align_to_index(pd.Series(family), yt.index, "family", ref_name="y_true")

    inside = (fam == target_family).to_numpy()
    out = {
        "overall": score(yt, yp),
        target_family: score(yt[inside], yp[inside]),
        "other": score(yt[~inside], yp[~inside]),
    }
    out["n"] = {"overall": len(yt), target_family: int(inside.sum()),
                "other": int((~inside).sum())}
    return out


def format_score_by_family(res: dict, target_family: str = "Picornaviridae") -> str:
    lines = []
    for key in ("overall", target_family, "other"):
        lines.append(f"--- {key}  (n = {res['n'][key]}) ---")
        lines.append(format_score(res[key]))
    return "\n".join(lines)
