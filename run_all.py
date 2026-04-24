"""
results/run_all.py
──────────────────
Master pipeline: data → HAR → HARQ → ML-HARQ → evaluation → tables.

Run from project root:
  python results/run_all.py

Flags:
  --quick   Use only last 2000 obs (faster for testing)
  --no-ml   Skip ML-HARQ (just replicate HAR + HARQ)
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ESTIMATION_WINDOW, RESULTS_DIR
from fetch_data import get_data
from har import rolling_forecast_har
from harq import rolling_forecast_harq, get_harq_betas
from ml_harq import rolling_forecast_ml_harq, rolling_forecast_harq_residual, compute_shap
from evaluation import compare_models, regime_analysis, print_summary

os.makedirs(RESULTS_DIR, exist_ok=True)


def main(quick: bool = False, no_ml: bool = False):
    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    df = get_data()
    if quick:
        df = df.iloc[-2000:]
        print(f"  Quick mode: using last {len(df)} observations.")

    actual = df["rv"]

    # ── 2. HAR ────────────────────────────────────────────────────────────────
    print("\n[2/5] Running HAR (rolling forecasts)...")
    har_fc = rolling_forecast_har(df, window=ESTIMATION_WINDOW)
    print(f"  HAR forecasts: {har_fc.notna().sum()} valid")

    # ── 3. HARQ ───────────────────────────────────────────────────────────────
    print("\n[3/5] Running HARQ (rolling forecasts)...")
    harq_fc = rolling_forecast_harq(df, window=ESTIMATION_WINDOW)
    print(f"  HARQ forecasts: {harq_fc.notna().sum()} valid")

    # ── 4. ML-HARQ ────────────────────────────────────────────────────────────
    forecasts = {"har_forecast": har_fc, "harq_forecast": harq_fc}

    if not no_ml:
        print("\n[4/5] Running ML-HARQ — LASSO  [Arch A: predict β₁,t]...")
        lasso_fc = rolling_forecast_ml_harq(df, window=ESTIMATION_WINDOW, model_type="lasso")
        print(f"  LASSO forecasts: {lasso_fc.notna().sum()} valid")

        print("\n[4/5] Running ML-HARQ — XGBoost  [Arch A: predict β₁,t]...")
        xgb_fc = rolling_forecast_ml_harq(df, window=ESTIMATION_WINDOW, model_type="xgb")
        print(f"  XGBoost forecasts: {xgb_fc.notna().sum()} valid")

        print("\n[4/5] Running ML-HARQ — Random Forest  [Arch A: predict β₁,t]...")
        rf_fc = rolling_forecast_ml_harq(df, window=ESTIMATION_WINDOW, model_type="rf")
        print(f"  Random Forest forecasts: {rf_fc.notna().sum()} valid")

        print("\n[4/5] Running HARQ + XGBoost residual  [Arch B: HARQ + ML correction]...")
        harq_xgb_fc = rolling_forecast_harq_residual(df, window=ESTIMATION_WINDOW, ml_type="xgb")
        print(f"  HARQ+XGB residual forecasts: {harq_xgb_fc.notna().sum()} valid")

        print("\n[4/5] Running HARQ + RF residual  [Arch B: HARQ + ML correction]...")
        harq_rf_fc = rolling_forecast_harq_residual(df, window=ESTIMATION_WINDOW, ml_type="rf")
        print(f"  HARQ+RF residual forecasts: {harq_rf_fc.notna().sum()} valid")

        forecasts["ml_harq_lasso_forecast"]    = lasso_fc
        forecasts["ml_harq_xgb_forecast"]      = xgb_fc
        forecasts["ml_harq_rf_forecast"]        = rf_fc
        forecasts["harq_resid_xgb_forecast"]   = harq_xgb_fc
        forecasts["harq_resid_rf_forecast"]     = harq_rf_fc
    else:
        print("\n[4/5] Skipping ML-HARQ (--no-ml flag).")

    # ── 5. Evaluation ─────────────────────────────────────────────────────────
    print("\n[5/5] Evaluating...")

    comparison = compare_models(actual, forecasts, benchmark="harq_forecast")
    print_summary(comparison)

    # Save main table
    comparison.to_csv(os.path.join(RESULTS_DIR, "main_comparison.csv"))
    print(f"  Saved: {RESULTS_DIR}/main_comparison.csv")

    # Regime analysis
    if not no_ml:
        regimes = regime_analysis(
            actual, forecasts, rq=df["rq"],
            benchmark="harq_forecast"
        )
        for regime, df_r in regimes.items():
            path = os.path.join(RESULTS_DIR, f"regime_{regime}.csv")
            df_r.to_csv(path)
            print(f"  Saved: {path}")

        print("\nRegime summary (rel. MSE vs HARQ):")
        for regime, df_r in regimes.items():
            print(f"  {regime}:")
            if "rel_mse" in df_r.columns:
                print("    " + df_r["rel_mse"].round(4).to_string())

    # HARQ betas over time
    print("\n  Computing rolling HARQ coefficients...")
    betas = get_harq_betas(df, window=ESTIMATION_WINDOW)
    betas.to_csv(os.path.join(RESULTS_DIR, "harq_betas.csv"))
    print(f"  Saved: {RESULTS_DIR}/harq_betas.csv")

    # SHAP values (last window)
    if not no_ml:
        print("\n  Computing SHAP values...")
        shap_df = compute_shap(df, window=ESTIMATION_WINDOW)
        shap_df.to_csv(os.path.join(RESULTS_DIR, "shap_values.csv"))
        print(f"  Saved: {RESULTS_DIR}/shap_values.csv")
        print("\n  Mean |SHAP| per feature:")
        print("    " + shap_df.abs().mean().sort_values(ascending=False).round(6).to_string())

    print("\n✓ Pipeline complete. Results in:", RESULTS_DIR)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use only last 2000 obs")
    parser.add_argument("--no-ml", action="store_true", help="Skip ML models")
    args = parser.parse_args()
    main(quick=args.quick, no_ml=args.no_ml)
