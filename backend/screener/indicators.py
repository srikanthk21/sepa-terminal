"""Technical indicator calculations using pandas and numpy."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from backend.config import MIN_HISTORY_BARS, TRADING_DAYS_1M, TRADING_DAYS_52W

RS_HORIZONS: tuple[tuple[str, int, float], ...] = (
    ("3m", 63, 0.40),
    ("6m", 126, 0.20),
    ("9m", 189, 0.20),
    ("12m", 252, 0.20),
)


def compute_stock_indicators(
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
) -> tuple[Optional[dict], Optional[str]]:
    """Compute SMAs, 52W range, 20D turnover, and weighted relative strength score.

    Returns (metrics_dict, None) on success or (None, skip_reason) if data is insufficient.
    """
    if df is None or df.empty:
        return None, "Empty price history"

    if len(df) < MIN_HISTORY_BARS:
        return (
            None,
            f"Insufficient history ({len(df)} trading days; need at least {MIN_HISTORY_BARS} for 200 SMA + 21D trend)",
        )

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    current_price = float(close.iloc[-1])
    if not np.isfinite(current_price) or current_price <= 0:
        return None, "Invalid latest closing price"

    sma_50_series = close.rolling(window=50, min_periods=50).mean()
    sma_150_series = close.rolling(window=150, min_periods=150).mean()
    sma_200_series = close.rolling(window=200, min_periods=200).mean()

    sma_50 = float(sma_50_series.iloc[-1])
    sma_150 = float(sma_150_series.iloc[-1])
    sma_200 = float(sma_200_series.iloc[-1])
    sma_200_prev = float(sma_200_series.iloc[-(TRADING_DAYS_1M + 1)])

    if not all(np.isfinite(v) for v in (sma_50, sma_150, sma_200, sma_200_prev)):
        return None, "NaN encountered in moving averages"

    window_52w = df.tail(TRADING_DAYS_52W)
    high_52w = float(window_52w["High"].max())
    low_52w = float(window_52w["Low"].min())

    if not np.isfinite(high_52w) or not np.isfinite(low_52w) or low_52w <= 0 or high_52w <= 0:
        return None, "Invalid 52-week high/low values"

    pct_above_52w_low = ((current_price - low_52w) / low_52w) * 100.0
    pct_from_52w_high = ((current_price - high_52w) / high_52w) * 100.0

    # 20-day average daily rupee turnover in Crores (1 Crore = 1e7 INR)
    turnover_20d = (close * volume).tail(20)
    avg_turnover_20d_cr = float(turnover_20d.mean() / 1e7) if not turnover_20d.empty else 0.0

    rs_raw_score = compute_weighted_relative_strength(close, benchmark_df)

    return {
        "current_price": round(current_price, 2),
        "sma_50": round(sma_50, 2),
        "sma_150": round(sma_150, 2),
        "sma_200": round(sma_200, 2),
        "sma_200_21d_ago": round(sma_200_prev, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "pct_above_52w_low": round(pct_above_52w_low, 2),
        "pct_from_52w_high": round(pct_from_52w_high, 2),
        "avg_turnover_20d_cr": round(avg_turnover_20d_cr, 2),
        "rs_raw_score": rs_raw_score,
        "bars": len(df),
    }, None


def _lookup_price_on_or_before(series: pd.Series, target_dt: pd.Timestamp) -> Optional[float]:
    """Lookup benchmark closing price on or immediately before target_dt."""
    if series.empty:
        return None
    # Normalize tz-naive timestamps if needed
    idx = series.index
    if getattr(idx, "tz", None) is not None and getattr(target_dt, "tz", None) is None:
        target_dt = target_dt.tz_localize(idx.tz)
    elif getattr(idx, "tz", None) is None and getattr(target_dt, "tz", None) is not None:
        target_dt = target_dt.tz_localize(None)

    pos = idx.searchsorted(target_dt, side="right") - 1
    if pos < 0:
        return None
    val = float(series.iloc[pos])
    return val if np.isfinite(val) and val > 0 else None


def compute_weighted_relative_strength(
    stock_close: pd.Series,
    benchmark_df: Optional[pd.DataFrame],
) -> Optional[float]:
    """Compute IBD-style 3M/6M/9M/12M weighted price performance relative to ^NSEI."""
    if len(stock_close) < 64:
        return None

    bench_close: Optional[pd.Series] = None
    if benchmark_df is not None and not benchmark_df.empty and "Close" in benchmark_df.columns:
        bench_close = benchmark_df["Close"].astype(float).dropna()

    end_dt = stock_close.index[-1]
    end_price = float(stock_close.iloc[-1])
    if end_price <= 0:
        return None

    bench_end: Optional[float] = None
    if bench_close is not None:
        bench_end = _lookup_price_on_or_before(bench_close, end_dt)

    weighted_sum = 0.0
    total_weight = 0.0

    for _label, lookback, weight in RS_HORIZONS:
        if len(stock_close) <= lookback:
            continue
        start_idx = -(lookback + 1)
        start_dt = stock_close.index[start_idx]
        start_price = float(stock_close.iloc[start_idx])
        if start_price <= 0 or not np.isfinite(start_price):
            continue

        stock_ret = (end_price / start_price) - 1.0
        rel_perf = stock_ret

        if bench_close is not None and bench_end is not None:
            bench_start = _lookup_price_on_or_before(bench_close, start_dt)
            if bench_start is not None and bench_start > 0:
                bench_ret = (bench_end / bench_start) - 1.0
                if (1.0 + bench_ret) > 0:
                    rel_perf = ((1.0 + stock_ret) / (1.0 + bench_ret)) - 1.0

        weighted_sum += weight * rel_perf
        total_weight += weight

    if total_weight <= 0:
        return None

    # Return percentage excess score for readability
    return round((weighted_sum / total_weight) * 100.0, 2)


def assign_rs_percentile_ratings(rs_scores: dict[str, Optional[float]]) -> dict[str, int]:
    """Convert raw RS scores into 1-99 percentile ratings across the universe."""
    valid = {sym: score for sym, score in rs_scores.items() if score is not None and np.isfinite(score)}
    if not valid:
        return {sym: 1 for sym in rs_scores}

    series = pd.Series(valid, dtype=float)
    n = len(series)
    if n == 1:
        only_sym = next(iter(valid))
        ratings = {only_sym: 99}
    else:
        # Rank from 0 to n-1 so lowest -> 1 and highest -> 99
        ranks = series.rank(method="average", ascending=True) - 1.0
        scaled = 1.0 + (ranks / (n - 1.0)) * 98.0
        ratings = {sym: int(np.clip(round(val), 1, 99)) for sym, val in scaled.items()}

    for sym in rs_scores:
        ratings.setdefault(sym, 1)
    return ratings
