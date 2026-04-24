"""
models/harq.py
──────────────
HARQ model (Bollerslev, Patton & Quaedvlieg, 2016) — main benchmark.

RV_t = β₀ + (β₁ + β₁Q·R̃Q^½_{t-1})·RV_{t-1}
            + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1} + u_t

Rewritten as OLS by adding interaction variable:
  Z_t = R̃Q^½_{t-1} · RV_{t-1}

where R̃Q^½ is demeaned within the estimation window.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from typing import Optional


HAR_FEATURES  = ["rv_d", "rv_w", "rv_m"]
TARGET        = "rv"


def _add_harq_interaction(train: pd.DataFrame,
                          test_row: Optional[pd.Series] = None):
    """
    Compute demeaned RQ^½ using the training window mean,
    then form the interaction variable harq_z = rq_sqrt_dm * rv_d.

    Returns (train_aug, test_row_aug) where test_row_aug may be None.
    """
    rq_sqrt_mean = train["rq_sqrt"].mean()

    train_aug = train.copy()
    train_aug["rq_sqrt_dm"] = train_aug["rq_sqrt"] - rq_sqrt_mean
    train_aug["harq_z"]     = train_aug["rq_sqrt_dm"] * train_aug["rv_d"]

    if test_row is not None:
        test_aug = test_row.copy()
        test_aug["rq_sqrt_dm"] = test_row["rq_sqrt"] - rq_sqrt_mean
        test_aug["harq_z"]     = test_aug["rq_sqrt_dm"] * test_aug["rv_d"]
        return train_aug, test_aug

    return train_aug, None


HARQ_FEATURES = ["rv_d", "harq_z", "rv_w", "rv_m"]


def fit_harq(train: pd.DataFrame) -> tuple[LinearRegression, float, float]:
    """
    Fit HARQ on training data.
    Returns (model, rq_sqrt_mean, rv_floor) where rv_floor is used to
    clip implausibly small predictions without corrupting QLIKE.
    """
    rq_sqrt_mean = train["rq_sqrt"].mean()
    rv_floor = float(train["rv"].quantile(0.05))
    train_aug, _ = _add_harq_interaction(train)
    X = train_aug[HARQ_FEATURES].values
    y = train_aug[TARGET].values
    model = LinearRegression().fit(X, y)
    return model, rq_sqrt_mean, rv_floor


def predict_harq(model: LinearRegression,
                 rq_sqrt_mean: float,
                 rv_floor: float,
                 row: pd.Series) -> float:
    row_aug = row.copy()
    row_aug["rq_sqrt_dm"] = row["rq_sqrt"] - rq_sqrt_mean
    row_aug["harq_z"]     = row_aug["rq_sqrt_dm"] * row_aug["rv_d"]
    x    = np.array([row_aug[f] for f in HARQ_FEATURES]).reshape(1, -1)
    pred = model.predict(x)[0]
    return max(pred, rv_floor)


def rolling_forecast_harq(df: pd.DataFrame,
                          window: int) -> pd.Series:
    """Out-of-sample rolling forecasts for HARQ."""
    n = len(df)
    forecasts = np.full(n, np.nan)

    for t in range(window, n):
        train = df.iloc[t - window: t]
        model, rq_mean, rv_floor = fit_harq(train)
        pred = predict_harq(model, rq_mean, rv_floor, df.iloc[t])
        forecasts[t] = pred

    return pd.Series(forecasts, index=df.index, name="harq_forecast")


def get_harq_betas(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Return rolling estimates of all HARQ coefficients — useful for
    visualising how β₁,t = β₁ + β₁Q·R̃Q^½ evolves over time.
    """
    records = []
    n = len(df)
    for t in range(window, n):
        train = df.iloc[t - window: t]
        rq_sqrt_mean = train["rq_sqrt"].mean()
        train_aug, _ = _add_harq_interaction(train)
        X = train_aug[HARQ_FEATURES].values
        y = train_aug[TARGET].values
        model = LinearRegression().fit(X, y)
        beta1_t = (model.coef_[0]                    # β₁
                   + model.coef_[1]                   # β₁Q
                   * (df.iloc[t]["rq_sqrt"] - rq_sqrt_mean))
        records.append({
            "date":   df.index[t],
            "beta0":  model.intercept_,
            "beta1":  model.coef_[0],
            "beta1Q": model.coef_[1],
            "beta2":  model.coef_[2],
            "beta3":  model.coef_[3],
            "beta1_t": beta1_t,
        })
    return pd.DataFrame(records).set_index("date")
