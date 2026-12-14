"""Unit tests for SEPA indicators, 8-point Trend Template rules, RS rating, and liquidity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.data.fetcher import _normalize_ohlcv_df
from backend.models import UniverseTicker
from backend.screener.base import ScanContext, StockSnapshot
from backend.screener.indicators import assign_rs_percentile_ratings, compute_stock_indicators
from backend.screener.rules.liquidity import LiquidityLayer
from backend.screener.rules.sepa_trend import SepaTrendLayer


def _make_ohlcv(prices: list[float], daily_volume: float = 500_000.0) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-04", periods=len(prices))
    close = np.array(prices, dtype=float)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(prices), daily_volume, dtype=float),
        },
        index=dates,
    )


def _ticker(sym: str) -> UniverseTicker:
    return UniverseTicker(symbol=sym, yahoo_ticker=f"{sym}.NS", name=f"{sym} Ltd.", industry="Tech")


def test_insufficient_history_is_gracefully_skipped():
    df = _make_ohlcv([100.0 + i * 0.2 for i in range(180)])
    metrics, reason = compute_stock_indicators(df)
    assert metrics is None
    assert "Insufficient history" in reason


def test_sepa_8_rules_pass_for_strong_stage2_uptrend():
    # Create 4 strong uptrending leaders and 6 flat/weak laggards so leaders get RS >= 70
    bench_df = _make_ohlcv([100.0 + i * 0.05 for i in range(280)])

    snapshots: dict[str, StockSnapshot] = {}

    # 3 strong Stage-2 leaders with accelerating prices
    for idx, sym in enumerate(["LEAD1", "LEAD2", "LEAD3"], start=1):
        # First 80 bars flat around 100, then steady climb to ~230+ so 50>150>200, 200 rising, >=30% above low, near high
        prices = [100.0] * 60 + [100.0 + i * (0.55 + idx * 0.05) for i in range(220)]
        df = _make_ohlcv(prices, daily_volume=1_500_000.0)  # ~₹30+ Cr turnover
        metrics, err = compute_stock_indicators(df, benchmark_df=bench_df)
        assert err is None
        snapshots[sym] = StockSnapshot(ticker=_ticker(sym), ohlcv=df, metrics=metrics)

    # 7 weak/downtrending stocks so leaders rank in top 30% (RS >= 70)
    for idx in range(1, 8):
        sym = f"WEAK{idx}"
        prices = [200.0 - i * 0.25 for i in range(280)]
        df = _make_ohlcv(prices, daily_volume=1_000_000.0)
        metrics, err = compute_stock_indicators(df, benchmark_df=bench_df)
        assert err is None
        snapshots[sym] = StockSnapshot(ticker=_ticker(sym), ohlcv=df, metrics=metrics)

    ctx = ScanContext(liquidity_filter=True, min_turnover_cr=10.0, min_rs_rating=70, benchmark_df=bench_df)
    liq_res = LiquidityLayer().evaluate_universe(snapshots, ctx)
    sepa_res = SepaTrendLayer().evaluate_universe(snapshots, ctx)

    assert liq_res["LEAD3"].passed is True
    assert sepa_res["LEAD3"].passed is True
    assert all(r.passed for r in sepa_res["LEAD3"].rules)
    assert snapshots["LEAD3"].metrics["rs_rating"] >= 70

    # Downtrending stock must fail SEPA
    assert sepa_res["WEAK1"].passed is False


def test_sepa_rule_7_rejects_stock_more_than_25pct_below_52w_high():
    # Rally to ~315, then pull back >30% (to ~217.5) so price < 0.75 * 52W High
    prices = [100.0] * 40 + [100.0 + i * 1.2 for i in range(180)] + [315.0 - i * 2.5 for i in range(40)]
    df = _make_ohlcv(prices, daily_volume=2_000_000.0)
    metrics, err = compute_stock_indicators(df)
    assert err is None
    snap = StockSnapshot(ticker=_ticker("PULLBACK"), ohlcv=df, metrics=metrics)
    sepa_res = SepaTrendLayer().evaluate_universe({"PULLBACK": snap}, ScanContext(min_rs_rating=1))
    rule7 = next(r for r in sepa_res["PULLBACK"].rules if r.rule_id == "SEPA_7")
    assert rule7.passed is False


def test_liquidity_toggle_filters_illiquid_stock_when_enabled():
    prices = [100.0 + i * 0.5 for i in range(260)]
    # Price ~230, volume 10,000 => ~₹23 Lakh = ₹0.23 Cr (< ₹10 Cr)
    df = _make_ohlcv(prices, daily_volume=10_000.0)
    metrics, err = compute_stock_indicators(df)
    assert err is None
    snap = StockSnapshot(ticker=_ticker("ILLIQ"), ohlcv=df, metrics=metrics)

    enabled_res = LiquidityLayer().evaluate_universe(
        {"ILLIQ": snap}, ScanContext(liquidity_filter=True, min_turnover_cr=10.0)
    )
    disabled_res = LiquidityLayer().evaluate_universe(
        {"ILLIQ": snap}, ScanContext(liquidity_filter=False, min_turnover_cr=10.0)
    )
    assert enabled_res["ILLIQ"].passed is False
    assert disabled_res["ILLIQ"].passed is True


def test_assign_rs_percentile_ratings_bounds():
    ratings = assign_rs_percentile_ratings({"A": -10.0, "B": 0.0, "C": 15.0, "D": 40.0, "E": None})
    assert ratings["D"] == 99
    assert ratings["A"] == 1
    assert ratings["E"] == 1
    assert 1 < ratings["B"] < ratings["C"] < 99


def test_normalize_ohlcv_handles_yfinance_ticker_price_multiindex():
    df = _make_ohlcv([100.0, 101.0, 102.0])
    df.columns = pd.MultiIndex.from_tuples([("^NSEI", c) for c in df.columns], names=["Ticker", "Price"])
    norm = _normalize_ohlcv_df(df)
    assert norm is not None
    assert list(norm.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(norm) == 3

