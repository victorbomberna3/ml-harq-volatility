"""
data/fetch_data.py
──────────────────
Downloads price data and computes RV / RQ proxies.

Data strategy (in order of preference):
  1. Oxford-Man Realised Library — has true RV and RQ from 5-min returns
  2. yfinance daily OHLCV — use Parkinson (1980) estimator as RV/RQ proxy

Oxford-Man columns used:
  rv5      → 5-min RV  (our RV proxy)
  rq5_ss   → 5-min RQ  (our RQ proxy, scaled)
  bv       → bipower variation (robustness)
"""

import os
import io
import time
import zipfile
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from config import (
    TICKER, START_DATE, END_DATE,
    OXFORD_MAN_URL, OXFORD_TICKER,
    WEEKLY_LAG, MONTHLY_LAG, CACHE_DIR,
)

os.makedirs(CACHE_DIR, exist_ok=True)


# ── Oxford-Man ────────────────────────────────────────────────────────────────

def load_oxford_man(ticker: str = OXFORD_TICKER) -> pd.DataFrame:
    """
    Download and parse the Oxford-Man Realised Library.
    Returns daily DataFrame with columns: rv, rq, bv, open_to_close return.
    """
    cache_path = os.path.join(CACHE_DIR, "oxford_man.parquet")
    if os.path.exists(cache_path):
        print("Loading Oxford-Man data from cache.")
        return pd.read_parquet(cache_path)

    print("Downloading Oxford-Man Realised Library (this may take ~30s)...")
    try:
        resp = requests.get(OXFORD_MAN_URL, timeout=60)
        resp.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(resp.content))
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df_raw = pd.read_csv(z.open(csv_name), index_col=0, parse_dates=True, low_memory=False)
    except Exception as e:
        print(f"Oxford-Man download failed: {e}")
        print("Falling back to yfinance daily data.")
        return None

    # Filter to requested ticker
    if "Symbol" in df_raw.columns:
        df = df_raw[df_raw["Symbol"] == ticker].copy()
    else:
        df = df_raw[df_raw.index.get_level_values(1) == ticker].copy() if df_raw.index.nlevels > 1 else df_raw

    # Standardise column names
    col_map = {
        "rv5":     "rv",
        "rv5_ss":  "rv",
        "rq5_ss":  "rq",
        "rq_ss":   "rq",
        "bv":      "bv",
        "open_to_close": "ret",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Keep only what we need
    keep = [c for c in ["rv", "rq", "bv", "ret"] if c in df.columns]
    df = df[keep].dropna(subset=["rv"])
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    df.to_parquet(cache_path)
    print(f"Oxford-Man data saved. Shape: {df.shape}")
    return df


# ── yfinance fallback ─────────────────────────────────────────────────────────

def load_yfinance(ticker: str = TICKER,
                  start: str = START_DATE,
                  end: str = END_DATE) -> pd.DataFrame:
    """
    Download daily OHLCV and compute:
      rv  = squared log-return  (simplest RV proxy)
      rq  = Parkinson (1980) range-based estimator as RQ proxy
      ret = log-return

    Retries up to 5 times with exponential back-off on rate-limit errors.
    Falls back to yf.Ticker.history() if yf.download() keeps failing.
    """
    cache_path = os.path.join(CACHE_DIR, f"yfinance_{ticker.replace('^','')}.parquet")
    if os.path.exists(cache_path):
        print("Loading yfinance data from cache.")
        return pd.read_parquet(cache_path)

    raw = pd.DataFrame()

    # --- attempt 1: Yahoo Finance v8 JSON API (direct, avoids yfinance rate limits) ---
    print(f"Downloading {ticker} from Yahoo Finance v8 API ({start} → {end})...")
    try:
        from datetime import datetime as dt
        p1 = int(dt.strptime(start, "%Y-%m-%d").timestamp())
        p2 = int(dt.strptime(end,   "%Y-%m-%d").timestamp())
        url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker.replace('^', '%5E')}"
        resp = requests.get(url,
                            params={"period1": p1, "period2": p2, "interval": "1d"},
                            headers={"User-Agent": "Mozilla/5.0"},
                            timeout=30)
        resp.raise_for_status()
        jdata = resp.json()
        result = jdata["chart"]["result"][0]
        ts  = pd.to_datetime(result["timestamp"], unit="s").normalize()
        q   = result["indicators"]["quote"][0]
        adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
        raw = pd.DataFrame({
            "Open": q["open"], "High": q["high"], "Low": q["low"],
            "Close": adj, "Volume": q["volume"],
        }, index=ts)
        raw = raw.dropna(subset=["Close"]).sort_index()
    except Exception as e:
        print(f"  Yahoo v8 failed ({e}), trying yfinance library...")
        raw = pd.DataFrame()

    # --- attempt 2-5: yfinance library with back-off ---
    if raw.empty:
        print(f"  Trying yfinance library ({start} → {end})...")
        for attempt in range(4):
            if attempt > 0:
                wait = 15 * (2 ** (attempt - 1))
                print(f"  Rate-limited, waiting {wait}s before retry {attempt+1}/4...")
                time.sleep(wait)
            try:
                raw = yf.download(ticker, start=start, end=end,
                                   auto_adjust=True, progress=False)
            except Exception:
                raw = pd.DataFrame()
            if not raw.empty:
                break

    if raw.empty:
        raise ValueError(f"No data returned for {ticker} after all download attempts.")

    # yfinance 0.2.x sometimes returns MultiIndex columns — flatten
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = pd.DataFrame(index=raw.index)
    df["ret"] = np.log(raw["Close"] / raw["Close"].shift(1))
    df["rv"]  = df["ret"] ** 2
    # Daily-frequency quarticity proxy: rv² ∝ σ⁴ (IQ ∝ IV² under GARCH-type models).
    # Parkinson estimates σ², not σ⁴, so it produces the wrong scale for HARQ.
    df["rq"]  = df["rv"] ** 2
    df = df.dropna()
    df.to_parquet(cache_path)
    print(f"yfinance data saved. Shape: {df.shape}")
    return df


# ── HAR feature construction ──────────────────────────────────────────────────

def build_har_features(df: pd.DataFrame,
                       weekly_lag: int = WEEKLY_LAG,
                       monthly_lag: int = MONTHLY_LAG) -> pd.DataFrame:
    """
    Add HAR regressors and HARQ interaction to the DataFrame.

    Columns added:
      rv_d   = RV_{t-1}          (daily lag)
      rv_w   = RV^(w)_{t-1}      (5-day average, lagged)
      rv_m   = RV^(m)_{t-1}      (22-day average, lagged)
      rq_sqrt = RQ^0.5_{t-1}     (square root of RQ)
      rq_sqrt_dm = demeaned rq_sqrt
      harq_z = rq_sqrt_dm * rv_d  (HARQ interaction variable)
    """
    out = df.copy()

    # Lagged RV regressors
    out["rv_d"] = out["rv"].shift(1)
    out["rv_w"] = out["rv"].shift(1).rolling(weekly_lag).mean()
    out["rv_m"] = out["rv"].shift(1).rolling(monthly_lag).mean()

    # RQ features
    out["rq_sqrt"]    = np.sqrt(out["rq"].shift(1))
    out["rq_sqrt_dm"] = out["rq_sqrt"] - out["rq_sqrt"].mean()
    out["harq_z"]     = out["rq_sqrt_dm"] * out["rv_d"]

    # Extra ML features (for feature set Z_{t-1})
    out["rq_sqrt_lag2"] = np.sqrt(out["rq"].shift(2))
    out["rq_sqrt_lag5"] = np.sqrt(out["rq"].shift(5))
    out["rv_rel"]       = out["rv_d"] / (out["rv_m"] + 1e-10)  # volatility-of-vol regime
    out["log_rv_d"]     = np.log(out["rv_d"] + 1e-10)
    out["log_rq_sqrt"]  = np.log(out["rq_sqrt"] + 1e-10)

    # Day-of-week dummy (Monday = 0)
    out["dow"] = out.index.dayofweek

    return out.dropna()


# ── Main ──────────────────────────────────────────────────────────────────────

def get_data(prefer_oxford: bool = True) -> pd.DataFrame:
    """
    Load data with Oxford-Man preferred, yfinance as fallback.
    Returns DataFrame with rv, rq, and all HAR features.
    """
    df = None
    if prefer_oxford:
        df = load_oxford_man()
    if df is None or df.empty:
        df = load_yfinance()

    df = df.loc[START_DATE:END_DATE]
    df = build_har_features(df)
    print(f"Final dataset: {df.shape[0]} observations, {df.shape[1]} columns")
    print(f"Date range: {df.index[0].date()} → {df.index[-1].date()}")
    return df


if __name__ == "__main__":
    data = get_data()
    print(data[["rv", "rq", "rv_d", "rv_w", "rv_m", "harq_z"]].describe())
