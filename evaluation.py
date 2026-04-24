"""
models/evaluation.py
────────────────────
Loss functions, DM test (Newey-West SE), and regime-conditional analysis.

References:
  - Diebold & Mariano (1995)
  - Newey & West (1987)
  - BPQ (2016) evaluation setup
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import NW_BANDWIDTH, N_REGIMES


# ── Loss functions ────────────────────────────────────────────────────────────

def mse(actual: np.ndarray, forecast: np.ndarray) -> float:
    e = actual - forecast
    return np.mean(e ** 2)


def qlike(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    QLIKE loss: y/ŷ − log(y/ŷ) − 1
    Asymmetric: penalises underestimation of variance more heavily.
    Standard in volatility forecasting literature.
    Days with actual = 0 (data artefacts, ~13 obs over 25 years) are dropped.
    """
    mask = actual > 0
    a = actual[mask]
    f = np.maximum(forecast[mask], 1e-16)
    ratio = a / f
    return np.mean(ratio - np.log(ratio) - 1)


def loss_differential(actual: np.ndarray,
                      forecast_a: np.ndarray,
                      forecast_b: np.ndarray,
                      loss: str = "mse") -> np.ndarray:
    """d_t = L(e_A_t) - L(e_B_t). Positive → A is worse."""
    if loss == "mse":
        la = (actual - forecast_a) ** 2
        lb = (actual - forecast_b) ** 2
    elif loss == "qlike":
        mask = actual > 0
        a  = actual[mask]
        fa = np.maximum(forecast_a[mask], 1e-16)
        fb = np.maximum(forecast_b[mask], 1e-16)
        full_la = np.zeros_like(actual, dtype=float)
        full_lb = np.zeros_like(actual, dtype=float)
        full_la[mask] = a / fa - np.log(a / fa) - 1
        full_lb[mask] = a / fb - np.log(a / fb) - 1
        la, lb = full_la, full_lb
    else:
        raise ValueError(f"Unknown loss: {loss}")
    return la - lb


# ── Newey-West standard error ─────────────────────────────────────────────────

def newey_west_se(x: np.ndarray, bandwidth: Optional[int] = None) -> float:
    """
    Newey-West HAC standard error for the mean of x.
    bandwidth = None → auto: floor(T^(1/3))
    """
    T = len(x)
    if bandwidth is None:
        bandwidth = int(np.floor(T ** (1 / 3)))

    xc   = x - x.mean()
    var  = np.mean(xc ** 2)
    for j in range(1, bandwidth + 1):
        w   = 1 - j / (bandwidth + 1)        # Bartlett kernel
        cov = np.mean(xc[j:] * xc[:-j])
        var += 2 * w * cov

    return np.sqrt(max(var, 0) / T)


# ── Diebold-Mariano test ──────────────────────────────────────────────────────

def dm_test(actual: np.ndarray,
            forecast_a: np.ndarray,
            forecast_b: np.ndarray,
            loss: str = "mse",
            bandwidth: Optional[int] = NW_BANDWIDTH) -> dict:
    """
    Two-sided DM test: H₀: equal forecast accuracy.
    Returns dict with statistic, p-value, mean loss differential,
    and interpretation (which model is better).

    Positive d̄ → model A is worse (B is better).
    """
    d = loss_differential(actual, forecast_a, forecast_b, loss)
    d_bar = d.mean()
    se    = newey_west_se(d, bandwidth)

    if se < 1e-12:
        return {"dm_stat": np.nan, "p_value": np.nan, "d_bar": d_bar,
                "se": se, "better": "equal", "significant": False}

    dm_stat = d_bar / se
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    better = "B" if d_bar > 0 else "A" if d_bar < 0 else "equal"

    return {
        "dm_stat":     round(dm_stat, 4),
        "p_value":     round(p_value, 4),
        "d_bar":       round(d_bar, 6),
        "se":          round(se, 6),
        "better":      better,
        "significant": p_value < 0.05,
    }


# ── Full model comparison ─────────────────────────────────────────────────────

def compare_models(actual: pd.Series,
                   forecasts: dict[str, pd.Series],
                   benchmark: str = "harq") -> pd.DataFrame:
    """
    Compare all models on MSE and QLIKE vs a benchmark using DM tests.

    forecasts: dict of {model_name: forecast_series}
    Returns DataFrame with rows = models, cols = metrics.
    """
    # Align all series, drop NaN
    combined = pd.DataFrame({"actual": actual, **forecasts}).dropna()
    act = combined["actual"].values

    rows = []
    for name, fc in forecasts.items():
        fc_arr = combined[name].values
        row = {
            "model":   name,
            "mse":     mse(act, fc_arr),
            "qlike":   qlike(act, fc_arr),
        }
        if name != benchmark and benchmark in forecasts:
            bm_arr = combined[benchmark].values
            for loss in ["mse", "qlike"]:
                dm = dm_test(act, fc_arr, bm_arr, loss=loss)
                row[f"dm_{loss}_stat"] = dm["dm_stat"]
                row[f"dm_{loss}_pval"] = dm["p_value"]
                row[f"dm_{loss}_sig"]  = dm["significant"]
                row[f"dm_{loss}_better"] = dm["better"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("model")

    # Relative MSE and QLIKE vs benchmark
    if benchmark in df.index:
        df["rel_mse"]   = df["mse"]   / df.loc[benchmark, "mse"]
        df["rel_qlike"] = df["qlike"] / df.loc[benchmark, "qlike"]

    return df


# ── Regime-conditional analysis ───────────────────────────────────────────────

def regime_analysis(actual: pd.Series,
                    forecasts: dict[str, pd.Series],
                    rq: pd.Series,
                    n_regimes: int = N_REGIMES,
                    benchmark: str = "harq") -> dict[str, pd.DataFrame]:
    """
    Split test set into n_regimes by RQ level and run compare_models per regime.
    Returns dict: {regime_label: comparison_DataFrame}
    """
    combined = pd.DataFrame({"actual": actual, "rq": rq, **forecasts}).dropna()
    labels   = pd.qcut(combined["rq"], q=n_regimes,
                       labels=["low_noise", "medium_noise", "high_noise"][:n_regimes])
    results = {}
    for regime in labels.unique():
        mask = labels == regime
        sub  = combined[mask]
        sub_forecasts = {k: sub[k] for k in forecasts}
        results[str(regime)] = compare_models(sub["actual"], sub_forecasts, benchmark)
    return results


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(comparison: pd.DataFrame) -> None:
    print("\n" + "═" * 70)
    print("MODEL COMPARISON RESULTS")
    print("═" * 70)
    cols = ["mse", "qlike", "rel_mse", "rel_qlike"]
    cols = [c for c in cols if c in comparison.columns]
    print(comparison[cols].round(6).to_string())
    print("─" * 70)

    dm_cols = [c for c in comparison.columns if c.startswith("dm_") and "pval" in c]
    if dm_cols:
        print("\nDM test p-values vs benchmark:")
        print(comparison[[c for c in comparison.columns if c.startswith("dm_")]].to_string())
    print("═" * 70 + "\n")
