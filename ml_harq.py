"""
models/ml_harq.py
─────────────────
Two ML-HARQ architectures:

Architecture A — β₁,t prediction (original):
  RV_t = β₀ + fML(Z_{t-1})·RV_{t-1} + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1}
  ML predicts the time-varying daily persistence coefficient β₁,t.
  Models: LASSO, XGBoost, Random Forest

Architecture B — HARQ residual correction (new):
  RV_t = HARQ_forecast_t + fML(Z_{t-1})
  ML predicts what HARQ gets wrong, on top of a stable HARQ baseline.
  More numerically stable; cleanest test of "does ML add to HARQ?"
  Models: XGBoost, Random Forest
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import shap

import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from config import XGB_PARAMS, RF_PARAMS, LASSO_ALPHAS


# ── Feature set Z_{t-1} ───────────────────────────────────────────────────────

ML_FEATURES = [
    "rq_sqrt",       # BPQ measurement-quality variable
    "rq_sqrt_lag2",
    "rq_sqrt_lag5",
    "rv_d",          # volatility level
    "rv_rel",        # vol relative to recent average (regime indicator)
    "log_rv_d",
    "log_rq_sqrt",
    "dow",           # day-of-week
]

HAR_RESIDUAL_FEATURES = ["rv_w", "rv_m"]
HARQ_FEATURES_OLS     = ["rv_d", "harq_z", "rv_w", "rv_m"]
TARGET = "rv"


# ── Shared helpers ────────────────────────────────────────────────────────────

def _compute_beta1_target(train: pd.DataFrame):
    """Implied daily slope β₁,t = residual(from rv_w,rv_m OLS) / rv_d."""
    X_wm = train[HAR_RESIDUAL_FEATURES].values
    y    = train[TARGET].values
    wm_model  = LinearRegression().fit(X_wm, y)
    residuals = y - wm_model.predict(X_wm)
    beta1     = residuals / (train["rv_d"].values + 1e-10)
    beta1     = np.clip(beta1, -5, 5)
    return pd.Series(beta1, index=train.index), wm_model


def _harq_fitted(train: pd.DataFrame):
    """
    Fit HARQ OLS on training data. Returns (model, rq_sqrt_mean, in-sample fitted).
    Duplicates harq.py logic to avoid circular imports.
    """
    rq_sqrt_mean = train["rq_sqrt"].mean()
    t = train.copy()
    t["rq_sqrt_dm"] = t["rq_sqrt"] - rq_sqrt_mean
    t["harq_z"]     = t["rq_sqrt_dm"] * t["rv_d"]
    X = t[HARQ_FEATURES_OLS].values
    y = t[TARGET].values
    model  = LinearRegression().fit(X, y)
    fitted = model.predict(X)
    return model, rq_sqrt_mean, fitted


def _rv_floor(train: pd.DataFrame) -> float:
    return float(train["rv"].quantile(0.05))


# ══════════════════════════════════════════════════════════════════════════════
# Architecture A: predict β₁,t  (LASSO / XGBoost / Random Forest)
# ══════════════════════════════════════════════════════════════════════════════

# ── LASSO ─────────────────────────────────────────────────────────────────────

def fit_lasso_mlharq(train: pd.DataFrame):
    beta1_target, wm_model = _compute_beta1_target(train)
    X      = train[ML_FEATURES].values
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    lasso  = LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=5000)
    lasso.fit(X_sc, beta1_target.values)
    return lasso, wm_model, scaler, _rv_floor(train)


def predict_lasso_mlharq(lasso, wm_model, scaler, rv_floor, row: pd.Series) -> float:
    X_sc      = scaler.transform(np.array([row[f] for f in ML_FEATURES]).reshape(1, -1))
    beta1_hat = lasso.predict(X_sc)[0]
    wm_pred   = wm_model.predict(np.array([row[f] for f in HAR_RESIDUAL_FEATURES]).reshape(1, -1))[0]
    return max(beta1_hat * row["rv_d"] + wm_pred, rv_floor)


# ── XGBoost ───────────────────────────────────────────────────────────────────

def fit_xgb_mlharq(train: pd.DataFrame):
    beta1_target, wm_model = _compute_beta1_target(train)
    X   = train[ML_FEATURES].values
    xgb = XGBRegressor(**XGB_PARAMS, verbosity=0)
    xgb.fit(X, beta1_target.values)
    return xgb, wm_model, _rv_floor(train)


def predict_xgb_mlharq(xgb, wm_model, rv_floor, row: pd.Series) -> float:
    beta1_hat = xgb.predict(np.array([row[f] for f in ML_FEATURES]).reshape(1, -1))[0]
    wm_pred   = wm_model.predict(np.array([row[f] for f in HAR_RESIDUAL_FEATURES]).reshape(1, -1))[0]
    return max(beta1_hat * row["rv_d"] + wm_pred, rv_floor)


# ── Random Forest ─────────────────────────────────────────────────────────────

def fit_rf_mlharq(train: pd.DataFrame):
    beta1_target, wm_model = _compute_beta1_target(train)
    X  = train[ML_FEATURES].values
    rf = RandomForestRegressor(**RF_PARAMS)
    rf.fit(X, beta1_target.values)
    return rf, wm_model, _rv_floor(train)


def predict_rf_mlharq(rf, wm_model, rv_floor, row: pd.Series) -> float:
    beta1_hat = rf.predict(np.array([row[f] for f in ML_FEATURES]).reshape(1, -1))[0]
    wm_pred   = wm_model.predict(np.array([row[f] for f in HAR_RESIDUAL_FEATURES]).reshape(1, -1))[0]
    return max(beta1_hat * row["rv_d"] + wm_pred, rv_floor)


# ── Rolling forecast (Architecture A) ─────────────────────────────────────────

def rolling_forecast_ml_harq(df: pd.DataFrame,
                              window: int,
                              model_type: str = "xgb") -> pd.Series:
    """model_type: 'xgb' | 'lasso' | 'rf'"""
    n = len(df)
    forecasts = np.full(n, np.nan)

    for t in range(window, n):
        train = df.iloc[t - window: t]
        row   = df.iloc[t]

        if model_type == "xgb":
            xgb, wm, floor = fit_xgb_mlharq(train)
            forecasts[t] = predict_xgb_mlharq(xgb, wm, floor, row)
        elif model_type == "lasso":
            lasso, wm, scaler, floor = fit_lasso_mlharq(train)
            forecasts[t] = predict_lasso_mlharq(lasso, wm, scaler, floor, row)
        elif model_type == "rf":
            rf, wm, floor = fit_rf_mlharq(train)
            forecasts[t] = predict_rf_mlharq(rf, wm, floor, row)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        if t % 100 == 0:
            print(f"  ML-HARQ ({model_type}): t={t}/{n}")

    return pd.Series(forecasts, index=df.index, name=f"ml_harq_{model_type}_forecast")


# ══════════════════════════════════════════════════════════════════════════════
# Architecture B: HARQ residual correction  (XGBoost / Random Forest)
# ══════════════════════════════════════════════════════════════════════════════

def fit_harq_residual(train: pd.DataFrame, ml_type: str = "xgb"):
    """
    Stage 1: fit HARQ → in-sample residuals.
    Stage 2: train ML to predict those residuals from Z_{t-1}.
    Returns (harq_model, rq_sqrt_mean, rv_floor, ml_model).
    """
    harq_model, rq_sqrt_mean, harq_fitted = _harq_fitted(train)
    residuals = train[TARGET].values - harq_fitted

    X = train[ML_FEATURES].values
    if ml_type == "xgb":
        ml_model = XGBRegressor(**XGB_PARAMS, verbosity=0)
    elif ml_type == "rf":
        ml_model = RandomForestRegressor(**RF_PARAMS)
    else:
        raise ValueError(f"Unknown ml_type: {ml_type}")
    ml_model.fit(X, residuals)

    return harq_model, rq_sqrt_mean, _rv_floor(train), ml_model


def predict_harq_residual(harq_model, rq_sqrt_mean, rv_floor,
                           ml_model, row: pd.Series) -> float:
    rq_sqrt_dm = row["rq_sqrt"] - rq_sqrt_mean
    harq_z     = rq_sqrt_dm * row["rv_d"]
    x_harq     = np.array([[row["rv_d"], harq_z, row["rv_w"], row["rv_m"]]])
    harq_pred  = max(float(harq_model.predict(x_harq)[0]), rv_floor)

    correction = ml_model.predict(np.array([row[f] for f in ML_FEATURES]).reshape(1, -1))[0]
    return max(harq_pred + correction, rv_floor)


def rolling_forecast_harq_residual(df: pd.DataFrame,
                                    window: int,
                                    ml_type: str = "xgb") -> pd.Series:
    """HARQ baseline + ML residual correction. ml_type: 'xgb' | 'rf'"""
    n = len(df)
    forecasts = np.full(n, np.nan)

    for t in range(window, n):
        train = df.iloc[t - window: t]
        row   = df.iloc[t]
        harq_model, rq_mean, floor, ml_model = fit_harq_residual(train, ml_type)
        forecasts[t] = predict_harq_residual(harq_model, rq_mean, floor, ml_model, row)

        if t % 100 == 0:
            print(f"  HARQ+{ml_type.upper()} residual: t={t}/{n}")

    return pd.Series(forecasts, index=df.index, name=f"harq_resid_{ml_type}_forecast")


# ── SHAP interpretability ─────────────────────────────────────────────────────

def compute_shap(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """SHAP values for XGBoost Architecture A (β₁,t prediction)."""
    train = df.iloc[-window:]
    xgb, _, _floor = fit_xgb_mlharq(train)
    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer.shap_values(train[ML_FEATURES].values)
    return pd.DataFrame(shap_vals, index=train.index, columns=ML_FEATURES)
