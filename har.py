"""
models/har.py
─────────────
HAR model (Corsi, 2009) — baseline.

RV_t = β₀ + β₁·RV_{t-1} + β₂·RV^(w)_{t-1} + β₃·RV^(m)_{t-1} + u_t

Estimated by OLS on a rolling window.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


FEATURES = ["rv_d", "rv_w", "rv_m"]
TARGET   = "rv"


def fit_har(train: pd.DataFrame):
    X = train[FEATURES].values
    y = train[TARGET].values
    model = LinearRegression().fit(X, y)
    rv_floor = float(train["rv"].quantile(0.05))
    return model, rv_floor


def predict_har(model: LinearRegression, rv_floor: float, row: pd.DataFrame) -> float:
    x = row[FEATURES].values.reshape(1, -1)
    pred = model.predict(x)[0]
    return max(pred, rv_floor)


def rolling_forecast_har(df: pd.DataFrame,
                         window: int) -> pd.Series:
    """
    Out-of-sample rolling forecasts for HAR.
    Returns Series of 1-step-ahead forecasts aligned with df.index.
    """
    n = len(df)
    forecasts = np.full(n, np.nan)

    for t in range(window, n):
        train = df.iloc[t - window: t]
        model, rv_floor = fit_har(train)
        pred  = predict_har(model, rv_floor, df.iloc[t])
        forecasts[t] = pred

    return pd.Series(forecasts, index=df.index, name="har_forecast")
