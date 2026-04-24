# ML-HARQ Research Project — Claude Code Context File

## Research Question

Can a machine learning model replace the linear HARQ correction term
`β₁ + β₁Q·RQ^½` with a richer function `fML(Z_{t-1})`, producing
significantly better **out-of-sample** volatility forecasts?

This sits in a three-way comparison:
- **Portfolio thesis**: unconstrained ML (XGBoost) as full return forecaster → catastrophic failure ("error maximiser problem", −61% total return)
- **BPQ (2016)**: linear, theory-constrained correction to measurement error → works well
- **ML-HARQ (this project)**: ML applied to a *specific, bounded, theoretically-identified* component → unknown, that's the thesis

The unifying theme: **when does imposing theoretical structure outperform flexible ML, and why?**

---

## Theoretical Background

### The Measurement Error Problem (BPQ 2016)

True daily variance is **Integrated Variance**: `IV_t = ∫σ²_s ds` (unobservable).

We observe **Realised Variance**: `RV_t = Σ r²_{t,i}` (sum of squared 5-min returns).

Error structure: `RV_t = IV_t + η_t`, where `Var(η_t) = 2Δ·IQ_t` (time-varying).

**Realised Quarticity**: `RQ_t = (M/3) Σ r⁴_{t,i}` — estimates `IQ_t`, proxies measurement error variance. Large `RQ_t` = noisy day.

### Attenuation Bias

OLS on `RV_t = β₀ + β₁·RV_{t-1}` gives:
`β̂₁ → φ₁ · 1/(1 + 2Δ·IQ/Var(IV))` — always biased toward zero.

### HAR Model (baseline)

`RV_t = β₀ + β₁·RV_{t-1} + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1} + u_t`

where `RV^(w)` = 5-day average, `RV^(m)` = 22-day average.

### HARQ Model (BPQ paper's contribution)

`RV_t = β₀ + (β₁ + β₁Q·R̃Q^½_{t-1})·RV_{t-1} + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1} + u_t`

where `R̃Q^½_{t-1} = RQ^½_{t-1} − mean(RQ^½)` (demeaned).

Estimated by OLS via interaction variable `Z_t = R̃Q^½_{t-1} · RV_{t-1}`.

Expected sign: `β₁Q < 0` (noisy days → shrink persistence).

### ML-HARQ Model (thesis extension)

`RV_t = β₀ + fML(Z_{t-1})·RV_{t-1} + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1} + u_t`

`fML` is trained to predict the time-varying daily slope `β₁,t`.

---

## Project Structure

```
ml_harq/
├── CLAUDE.md              ← THIS FILE — always read first
├── RESEARCH_CONTEXT.md    ← Full academic background (from ATSA study doc)
├── requirements.txt
├── config.py              ← All global settings (tickers, dates, window sizes)
├── data/
│   ├── fetch_data.py      ← Download price data via yfinance
│   ├── compute_rv_rq.py   ← Compute RV and RQ from returns
│   └── cache/             ← Saved parquet files
├── models/
│   ├── har.py             ← HAR model (baseline)
│   ├── harq.py            ← HARQ model (BPQ benchmark)
│   ├── ml_harq.py         ← ML-HARQ (XGBoost + feature engineering)
│   └── evaluation.py      ← MSE, QLIKE, DM test, Newey-West SE
├── results/
│   ├── run_all.py         ← Master script: runs full pipeline
│   └── tables/            ← Output CSVs and LaTeX tables
├── notebooks/
│   └── exploration.ipynb  ← EDA, ACF/PACF plots, sanity checks
└── README.md
```

---

## Key Implementation Rules

1. **All evaluation is out-of-sample** — rolling window, no look-ahead.
2. **Rolling window**: 1000 trading days estimation, roll forward 1 day at a time.
3. **RV and RQ computed from daily returns as proxy** (1-min intraday not available via yfinance; use daily returns with scaling adjustment, or 1-day RV = r²_t as simplified proxy — document this assumption clearly).
4. **Loss functions**: MSE and QLIKE (`y/ŷ - log(y/ŷ) - 1`).
5. **DM test** always uses Newey-West standard errors (bandwidth = floor(T^(1/3))).
6. **XGBoost** is the primary ML model. LASSO as a linear benchmark between HAR and XGBoost.
7. **SHAP values** for fML interpretability — which features drive β₁,t?
8. **Three regimes**: split test set into terciles by RQ (low/medium/high noise). Report gains per regime.

## Data Note

yfinance provides daily OHLCV. True RV requires intraday data. Two options:
- **Simple proxy**: use daily squared log-returns as RV proxy, use (High-Low)²/(8·ln2) (Parkinson estimator) as RQ proxy.
- **Better**: download 1-hour bars from yfinance (available for ~2 years) for recent period.
- **Best**: use Oxford-Man realised library data (free, open-source, has RV and RQ for major indices). See: https://realized.oxford-man.ox.ac.uk/

**Recommended**: Oxford-Man for S&P 500 (SPX), then validate on EURO STOXX 50 (European novelty angle).

---

## Three Possible Outcomes & Thesis Narrative

| Outcome | Finding | Narrative |
|---|---|---|
| ML beats HARQ (sig. DM) | Nonlinear correction captures dynamics linear β₁Q·RQ^½ misses | ML learns richer measurement-error-aware persistence function |
| ML matches HARQ | Linear correction is near-optimal | BPQ's theoretical motivation is tight; flexibility adds noise not signal |
| ML underperforms HARQ | Overfitting despite rolling window | Mirrors portfolio thesis: constrained theory > flexible ML in loss-amplifying environments |

**All three outcomes are publishable.** The underperformance outcome is the most intellectually interesting given the portfolio thesis finding.

---

## Current Status

- [ ] Data pipeline (fetch + RV/RQ computation)
- [ ] HAR baseline
- [ ] HARQ replication
- [ ] Feature engineering for ML-HARQ
- [ ] Rolling-window XGBoost training
- [ ] Evaluation (MSE, QLIKE, DM tests)
- [ ] Regime-conditional analysis
- [ ] SHAP interpretability
- [ ] LaTeX results tables

---

## Academic References

- Bollerslev, T., Patton, A.J., Quaedvlieg, R. (2016). "Exploiting the Errors: A Simple Approach for Improved Volatility Forecasting." *Journal of Econometrics*, 192(1), 1–18.
- Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, 7(2), 174–196.
- Diebold, F.X., Mariano, R.S. (1995). "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics*, 13(3), 253–263.
