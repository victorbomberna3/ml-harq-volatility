# config.py — Global settings for ML-HARQ project

# ── Data ──────────────────────────────────────────────────────────────────────
TICKER = "^GSPC"          # S&P 500 (daily data via yfinance)
START_DATE = "2000-01-01"
END_DATE   = "2024-12-31"

# Oxford-Man realised library (preferred if available)
OXFORD_MAN_URL = "https://realized.oxford-man.ox.ac.uk/images/oxfordmanrealizedlibrary.zip"
OXFORD_TICKER  = ".SPX"   # S&P 500 in Oxford-Man dataset

# ── Rolling window ────────────────────────────────────────────────────────────
ESTIMATION_WINDOW = 1000  # trading days (~4 years), matching BPQ (2016)
MIN_TRAIN_SIZE    = 500   # minimum before first OOS forecast

# ── HAR lags ──────────────────────────────────────────────────────────────────
DAILY_LAG   = 1
WEEKLY_LAG  = 5
MONTHLY_LAG = 22

# ── ML-HARQ (XGBoost) ─────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     200,
    "max_depth":        3,       # shallow trees — avoid overfitting
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "random_state":     42,
    "n_jobs":           -1,
}
RF_PARAMS = {
    "n_estimators":   200,
    "max_depth":      5,
    "min_samples_leaf": 5,
    "max_features":   0.8,
    "random_state":   42,
    "n_jobs":         -1,
}
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0]  # grid for CV

# ── Evaluation ────────────────────────────────────────────────────────────────
LOSS_FUNCTIONS  = ["mse", "qlike"]
NW_BANDWIDTH    = None   # None → auto: floor(T^(1/3))
DM_SIGNIFICANCE = 0.05

# ── Regime analysis ───────────────────────────────────────────────────────────
N_REGIMES = 3            # terciles of RQ: low / medium / high noise

# ── Output ────────────────────────────────────────────────────────────────────
RESULTS_DIR  = "results/tables"
CACHE_DIR    = "data/cache"
