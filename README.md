# ML-HARQ: Can ML Learn a Better Volatility Correction Than HARQ?

**Research question**: Can a machine learning model replace the linear HARQ
correction term `β₁ + β₁Q·RQ^½` with a richer function `fML(Z_{t-1})`,
producing significantly better out-of-sample volatility forecasts?

Based on: Bollerslev, Patton & Quaedvlieg (2016), *Journal of Econometrics*.

---

## Quick Start

```bash
pip install -r requirements.txt

# Full pipeline (takes ~30 min for full dataset)
python results/run_all.py

# Quick test run (last 2000 obs, ~3 min)
python results/run_all.py --quick

# HAR + HARQ only, skip ML
python results/run_all.py --no-ml
```

## Data

The pipeline tries Oxford-Man Realised Library first (true RV/RQ from 5-min returns),
then falls back to yfinance daily data with Parkinson estimator proxies.
Data is cached in `data/cache/` after first download.

## Models

| Model | Description |
|-------|-------------|
| HAR | Corsi (2009) baseline |
| HARQ | BPQ (2016) linear correction |
| ML-HARQ (LASSO) | Sparse linear extension |
| ML-HARQ (XGBoost) | Nonlinear tree-based extension |

## Outputs

All results saved to `results/tables/`:
- `main_comparison.csv` — MSE, QLIKE, DM test statistics
- `regime_*.csv` — performance per RQ tercile
- `harq_betas.csv` — rolling HARQ coefficients over time
- `shap_values.csv` — SHAP feature importance for XGBoost

## Project Context

See `CLAUDE.md` for full research context and theoretical background.
See `RESEARCH_CONTEXT.md` for the complete ATSA study document.
