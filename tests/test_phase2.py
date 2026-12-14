"""Unit and API tests for Phase 2 VCP detection, Fundamentals, and Chart History."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.data.fetcher import FetchOutput
from backend.db.repository import WatchlistRepository
from backend.models import UniverseTicker
from backend.screener.base import ScanContext, ScreeningLayer
from backend.screener.pipeline import ScreeningPipeline
from backend.screener.rules.fundamentals import evaluate_fundamental_metrics
from backend.screener.rules.vcp_detector import analyze_vcp


def _make_vcp_actionable_df() -> pd.DataFrame:
    """Create 120 bars with progressive volatility contraction, tight right side, and VDU."""
    dates = pd.bdate_range(end="2026-12-04", periods=120)
    # Early volatile base (bars 0..59): swings 100 -> 130 -> 108
    early_close = np.concatenate([
        np.linspace(100, 128, 25),
        np.linspace(128, 108, 20),
        np.linspace(108, 125, 15),
    ])
    # Mid contraction (bars 60..104): swings 125 -> 117 -> 124
    mid_close = np.concatenate([
        np.linspace(125, 117, 20),
        np.linspace(117, 124, 25),
    ])
    # Tight right side (bars 105..119): tight 122.5 -> 123.5
    right_close = np.linspace(122.5, 123.5, 15)
    close = np.concatenate([early_close, mid_close, right_close])

    high = close.copy()
    low = close.copy()
    high[:60] *= 1.035
    low[:60] *= 0.965
    high[60:105] *= 1.015
    low[60:105] *= 0.985
    high[105:] *= 1.005
    low[105:] *= 0.995

    volume = np.concatenate([
        np.full(105, 1_000_000.0),
        np.full(15, 350_000.0),  # sharp VDU (< 75% of 50D avg)
    ])

    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def test_vcp_detects_ready_and_actionable_setup_with_vdu_and_pivot():
    df = _make_vcp_actionable_df()
    # Close 123.5 is -0.44% below pivot ~124.05 on dry volume -> Ready / Near Pivot
    vcp_ready = analyze_vcp(df, sma_50=121.0)
    assert vcp_ready["tight_right_side"] is True
    assert vcp_ready["volume_dry_up"] is True
    assert vcp_ready["setup_status"] == "Ready"
    assert vcp_ready["pivot_price"] >= 123.5
    assert -4.0 <= vcp_ready["pct_from_pivot"] < 0.0
    assert vcp_ready["stop_loss"] < vcp_ready["pivot_price"]
    assert 2.5 <= vcp_ready["risk_pct"] <= 8.0

    # Breaking through pivot (+0.8% above pivot) -> Actionable
    df_brk = df.copy()
    df_brk.iloc[-1, df_brk.columns.get_loc("Close")] = 125.0
    df_brk.iloc[-1, df_brk.columns.get_loc("High")] = 125.2
    df_brk.iloc[-1, df_brk.columns.get_loc("Volume")] = 1_500_000.0
    vcp_act = analyze_vcp(df_brk, sma_50=121.0)
    assert 0.0 <= vcp_act["pct_from_pivot"] <= 2.0
    assert vcp_act["setup_status"] == "Actionable"


def test_vcp_flags_extended_above_50sma():
    df = _make_vcp_actionable_df()
    # Pivot ~124.05 vs 50 SMA 110.0 (+12.8%, Caution <= 15%) -> Ready (not Extended)
    vcp_caution = analyze_vcp(df, sma_50=110.0)
    assert vcp_caution["ext_50sma_status"] == "caution"
    assert vcp_caution["setup_status"] == "Ready"

    # Pivot ~124.05 vs 50 SMA 95.0 (+30.6% > 15%) even with tight right side -> Extended (never Actionable!)
    df_brk = df.copy()
    df_brk.iloc[-1, df_brk.columns.get_loc("Close")] = 125.0
    df_brk.iloc[-1, df_brk.columns.get_loc("High")] = 125.2
    vcp_ext_50 = analyze_vcp(df_brk, sma_50=95.0)
    assert vcp_ext_50["ext_pivot_50sma_pct"] > 15.0
    assert vcp_ext_50["ext_50sma_status"] == "fail"
    assert vcp_ext_50["setup_status"] == "Extended"
    assert vcp_ext_50["status_label"] == "Extended — Wait for 50 SMA"

    # > +2% above pivot -> Extended regardless of 50 SMA
    df_breakout = df.copy()
    df_breakout.iloc[-1, df_breakout.columns.get_loc("Close")] = 132.0
    df_breakout.iloc[-1, df_breakout.columns.get_loc("High")] = 132.5
    vcp_ext_piv = analyze_vcp(df_breakout, sma_50=128.0)
    assert vcp_ext_piv["pct_from_pivot"] > 5.0
    assert vcp_ext_piv["setup_status"] == "Extended"


def test_vcp_peak_to_trough_ignores_rallies_and_measures_pullbacks():
    dates = pd.bdate_range(end="2026-12-04", periods=100)
    # Construct a pure monotonic rally in T1 (bars 10..54) where Low always precedes High
    close = np.linspace(100.0, 200.0, 100)
    high = close + 0.5
    low = close - 0.5
    # Ensure each bar's low >= prior bar's high during bars 10..54 so there is zero pullback in T1
    for i in range(10, 55):
        low[i] = 100.0 + (i - 10) * 2.0
        high[i] = low[i] + 1.0
        close[i] = low[i] + 0.8

    # In T2 (bars 55..79): clear peak at bar 60 (high=220) -> trough at bar 70 (low=198) => 10.0% pullback
    for i in range(55, 80):
        low[i] = 205.0
        high[i] = 207.0
        close[i] = 206.0
    high[60] = 220.0
    low[70] = 198.0

    # In T3 (bars 80..89): peak at bar 82 (high=210) -> trough at bar 86 (low=199.5) => 5.0% pullback
    for i in range(80, 90):
        low[i] = 204.0
        high[i] = 206.0
        close[i] = 205.0
    high[82] = 210.0
    low[86] = 199.5

    # In T4 (bars 90..99): peak at bar 93 (high=208) -> trough at bar 96 (low=203.84) => 2.0% pullback
    for i in range(90, 100):
        low[i] = 205.0
        high[i] = 206.5
        close[i] = 206.0
    high[93] = 208.0
    low[96] = 203.84

    df = pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": np.full(100, 500_000.0)},
        index=dates,
    )
    vcp = analyze_vcp(df, sma_50=195.0)
    # T1 pure rally is ignored (0%), leaving T2=10.0%, T3=5.0%, T4=2.0%
    assert vcp["contraction_sequence_pct"] == [10.0, 5.0, 2.0]
    assert vcp["contraction_count"] == 2
    assert vcp["progressive_contraction"] is True


def test_vcp_pivot_excludes_current_bar_uses_10d_and_filters_outlier_wick():
    df = _make_vcp_actionable_df()

    # 1. Put an old swing high 13 bars back (index -13, outside [-11:-1]) -> must be ignored
    df.iloc[-13, df.columns.get_loc("High")] = 150.0

    # 2. Simulate an intraday breakout on the latest bar (-1) well above prior 10D highs (~124.05)
    df.iloc[-1, df.columns.get_loc("High")] = 132.0
    df.iloc[-1, df.columns.get_loc("Close")] = 131.0
    vcp_breakout = analyze_vcp(df, sma_50=125.0)
    assert vcp_breakout["pivot_price"] < 125.0
    assert vcp_breakout["pct_from_pivot"] > 0.0

    # 3. Put a single >3% outlier wick in the prior 10-day window (index -5) -> falls back to 2nd highest
    second_highest = float(df["High"].iloc[-11:-1].max())
    df.iloc[-5, df.columns.get_loc("High")] = round(second_highest * 1.05, 2)  # +5% > 3%
    vcp_wick = analyze_vcp(df, sma_50=125.0)
    assert vcp_wick["pivot_price"] == round(second_highest, 2)

    # 4. Within 3% threshold (+2%) -> keeps the highest high in [-11:-1]
    within_3pct_high = round(second_highest * 1.02, 2)
    df.iloc[-5, df.columns.get_loc("High")] = within_3pct_high
    vcp_normal = analyze_vcp(df, sma_50=125.0)
    assert vcp_normal["pivot_price"] == within_3pct_high


def test_fundamental_missing_fields_mark_na_without_crash():
    status_na, rules_na = evaluate_fundamental_metrics(
        {"sales_growth_yoy_pct": None, "eps_growth_yoy_pct": 25.0, "roe_pct": None, "market_cap_cr": None}
    )
    assert status_na == "na"
    assert rules_na[0].actual == "N/A"
    assert rules_na[1].passed is True

    status_fail, _ = evaluate_fundamental_metrics(
        {"sales_growth_yoy_pct": 10.0, "eps_growth_yoy_pct": None}
    )
    assert status_fail == "fail"

    status_pass, _ = evaluate_fundamental_metrics(
        {"sales_growth_yoy_pct": 18.5, "eps_growth_yoy_pct": 24.0, "roe_pct": 19.0, "market_cap_cr": 50000.0}
    )
    assert status_pass == "pass"


class _SpyPhase2Layer(ScreeningLayer):
    name = "fundamentals"

    def __init__(self) -> None:
        self.evaluated_symbols: list[str] = []

    def evaluate_universe(self, snapshots, context):
        self.evaluated_symbols = sorted(snapshots.keys())
        return {}


class _StubFetcherPhase2:
    def fetch_universe(self, tickers: list[UniverseTicker], progress_cb=None) -> FetchOutput:
        dates = pd.bdate_range(end="2026-12-04", periods=280)
        bench = pd.DataFrame(
            {
                "Open": np.linspace(22000, 24000, 280),
                "High": np.linspace(22100, 24100, 280),
                "Low": np.linspace(21900, 23900, 280),
                "Close": np.linspace(22000, 24000, 280),
                "Volume": np.full(280, 1e8),
            },
            index=dates,
        )
        out = FetchOutput(benchmark_df=bench)
        for idx, t in enumerate(tickers):
            if idx < 10:
                close = np.array([100.0] * 60 + [100.0 + i * (0.6 + idx * 0.02) for i in range(220)])
            else:
                close = np.array([300.0 - i * 0.25 for i in range(280)])
            out.ohlcv_by_symbol[t.symbol] = pd.DataFrame(
                {
                    "Open": close * 0.995,
                    "High": close * 1.01,
                    "Low": close * 0.99,
                    "Close": close,
                    "Volume": np.full(280, 2_000_000.0),
                },
                index=dates,
            )
        return out

    def fetch_single_history(self, yahoo_ticker: str) -> pd.DataFrame:
        dates = pd.bdate_range(end="2026-12-04", periods=280)
        close = np.array([100.0] * 60 + [100.0 + i * 0.7 for i in range(220)])
        return pd.DataFrame(
            {
                "Open": close * 0.995,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(280, 2_000_000.0),
            },
            index=dates,
        )


def test_phase2_runs_only_on_phase1_survivors_and_history_endpoint(tmp_path, monkeypatch):
    spy = _SpyPhase2Layer()
    test_repo = WatchlistRepository(db_path=tmp_path / "phase2.db")
    test_pipeline = ScreeningPipeline(
        fetcher=_StubFetcherPhase2(),
        phase2_layers=[spy],
    )
    monkeypatch.setattr(main_module, "repo", test_repo)
    monkeypatch.setattr(main_module, "pipeline", test_pipeline)

    client = TestClient(main_module.app)
    resp = client.post("/api/scan?sync=true", json={"universe": "nifty50"})
    assert resp.status_code == 200
    data = resp.json()
    # Only the Phase 1 survivors (< 50) should reach Phase 2!
    assert 0 < len(spy.evaluated_symbols) == data["qualifying_count"] < 50

    sample_sym = data["watchlist"][0]["symbol"]
    hist_resp = client.get(f"/api/stock/{sample_sym}/history?days=150&scan_id={data['scan_id']}")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["symbol"] == sample_sym
    assert hist["days"] == 150
    assert len(hist["bars"]) == 150
    assert hist["pivot_price"] is not None
    assert hist["stop_loss"] is not None
    assert hist["bars"][-1]["sma_200"] is not None


def _make_swing_df(swings: list[tuple[float, float]], right_close: float, vols: list[float] | None = None) -> pd.DataFrame:
    """Build synthetic OHLCV bars from explicit (peak_high, trough_low) swing tuples."""
    prices: list[tuple[float, float, float]] = []
    for peak, trough in swings:
        for val in np.linspace(peak * 0.98, peak, 4):
            prices.append((val, val * 0.995, val * 0.998))
        prices[-1] = (peak, peak * 0.99, peak * 0.995)
        for val in np.linspace(peak * 0.99, trough * 1.01, 4):
            prices.append((val * 1.005, val, val * 1.002))
        prices[-1] = (trough * 1.01, trough, trough * 1.002)
        for val in np.linspace(trough * 1.005, max(trough * 1.01, peak * 0.985), 3):
            hi = min(peak * 0.99, val * 1.002)
            lo = max(trough * 1.002, val * 0.998)
            prices.append((hi, lo, (hi + lo) / 2.0))
    # Final bar
    prices.append((right_close * 1.002, right_close * 0.996, right_close))

    dates = pd.bdate_range(end="2026-12-14", periods=len(prices))
    high = np.array([p[0] for p in prices], dtype=float)
    low = np.array([p[1] for p in prices], dtype=float)
    close = np.array([p[2] for p in prices], dtype=float)
    vol_arr = np.array(vols, dtype=float) if vols is not None else np.full(len(prices), 500_000.0)
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": vol_arr},
        index=dates,
    )


def test_cross_base_breakout_resets_active_base():
    # Old base around 100 (100->85), then >20% breakout to 125 with new contractions (125->115, 124->120)
    swings = [
        (100.0, 85.0),
        (99.0, 91.0),
        (125.0, 115.0),
        (124.0, 120.0),
    ]
    df = _make_swing_df(swings, right_close=122.5)
    vcp = analyze_vcp(df, sma_50=116.0)
    # Old base contractions (around 100) must be excluded; base ceiling should be 125.0
    assert vcp["base_ceiling_price"] == 125.0
    assert len(vcp["contractions"]) == 2
    assert vcp["contractions"][0]["peak_price"] == 125.0
    assert vcp["pattern_type"] == "Classic VCP"


def test_non_monotonic_contraction_fails_strict_gate():
    # 11.7% -> 8.4% -> 9.9% -> 3.9% expands mid-base by +17.9% (must fail!)
    swings = [
        (100.0, 88.3),   # 11.7%
        (99.5, 91.14),   # 8.4%
        (99.8, 89.92),   # 9.9% (+17.9% expansion > 5% tolerance)
        (99.6, 95.72),   # 3.9%
    ]
    df = _make_swing_df(swings, right_close=98.5)
    vcp = analyze_vcp(df, sma_50=95.0)
    assert vcp["contraction_status"] == "fail"
    assert vcp["progressive_contraction"] is False
    assert vcp["setup_status"] == "Developing"


def test_structural_stop_guardrail_and_max_risk_cap():
    # Case 1: Normal T_last low (95.5) -> stop = 95.5 * 0.995 = 95.02 (0.5% below T_last low)
    swings = [(100.0, 88.0), (99.5, 94.0), (99.8, 95.5)]
    df = _make_swing_df(swings, right_close=99.0)
    vcp = analyze_vcp(df, sma_50=96.0)
    assert vcp["stop_loss"] == round(95.5 * 0.995, 2)
    assert "0.5% below T3 low" in vcp["stop_source"]
    assert vcp["risk_passed"] is True

    # Case 2: Too tight T_last low (97.8 -> 2.0% swing, 2.49% < 2.5% min) triggers guardrail fallback
    swings_tight = [(100.0, 88.0), (99.5, 95.0), (99.8, 97.8)]
    df_tight = _make_swing_df(swings_tight, right_close=99.2)
    vcp_guard = analyze_vcp(df_tight, sma_50=96.0)
    assert vcp_guard["risk_pct"] >= 2.5
    assert "guardrail" in vcp_guard["stop_source"]

    # Case 3: Wide T_last low (88.0 -> >8% risk) fails Risk Gate without clamping
    swings_wide = [(100.0, 84.0), (99.5, 88.0)]
    df_wide = _make_swing_df(swings_wide, right_close=98.0)
    vcp_wide = analyze_vcp(df_wide, sma_50=94.0)
    assert vcp_wide["risk_pct"] > 8.0
    assert vcp_wide["risk_passed"] is False
    assert vcp_wide["setup_status"] == "Developing"


def test_vdu_uses_50d_median_to_resist_volume_spike_outliers():
    # Construct 60 bars: 50 normal days @ 100,000 volume + 5 massive 4x spikes @ 450,000
    # Mean of 50D would be inflated (~135,000), making 95,000 look dry (<75% mean),
    # whereas Median stays 100,000 so 95,000 is 95% (NOT dried up!)
    dates = pd.bdate_range(end="2026-12-14", periods=60)
    close = np.full(60, 100.0)
    vol = np.full(60, 100_000.0)
    vol[15:20] = 450_000.0  # 4.5x spike outliers
    vol[-10:] = 95_000.0    # 95% of median (not dried up!)
    df = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": vol},
        index=dates,
    )
    vcp = analyze_vcp(df, sma_50=95.0)
    assert vcp["vol_50d_median"] == 100_000.0
    assert vcp["vol_dry_up_pct"] == 95.0
    assert vcp["volume_dry_up"] is False


def test_fundamental_growth_acceleration_informational_badge():
    from backend.screener.rules.fundamentals import _assess_growth_acceleration

    # 3 YoY quarters accelerating: Q2=12% -> Q1=20% -> Q0=35% (newest first: [35, 20, 12])
    s_acc, e_acc, label, _ = _assess_growth_acceleration([35.0, 20.0, 12.0], [50.0, 30.0, 18.0])
    assert s_acc is True
    assert e_acc is True
    assert label == "2Q+ Accel"

    # Single quarter only -> non-blocking N/A
    s_na, e_na, label_na, detail_na = _assess_growth_acceleration([22.0], [30.0])
    assert s_na is None and e_na is None
    assert label_na == "N/A"
    assert "single-quarter" in detail_na

