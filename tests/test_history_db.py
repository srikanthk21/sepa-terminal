"""Tests for SQLite OHLCV history persistence and latest-price incremental sync."""

from __future__ import annotations

import numpy as np
import pandas as pd

import backend.data.fetcher as fetcher_module
from backend.data.fetcher import MarketDataFetcher
from backend.db.repository import WatchlistRepository
from backend.models import UniverseTicker


def _make_daily_df(end_date: str, periods: int, base_close: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=periods)
    close = np.array([base_close + i * 0.5 for i in range(periods)], dtype=float)
    return pd.DataFrame(
        {
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": np.full(periods, 1_000_000.0, dtype=float),
        },
        index=dates,
    )


def _make_batch_raw(symbol_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = {}
    for sym, df in symbol_dfs.items():
        frames[sym] = df
    return pd.concat(frames, axis=1)


def test_db_backfill_then_latest_quote_only(tmp_path, monkeypatch):
    repo = WatchlistRepository(db_path=tmp_path / "hist.db")
    fetcher = MarketDataFetcher(batch_size=10, batch_delay=0.0, history_repo=repo)

    tickers = [
        UniverseTicker(symbol="AAA", yahoo_ticker="AAA.NS", name="AAA Ltd"),
        UniverseTicker(symbol="BBB", yahoo_ticker="BBB.NS", name="BBB Ltd"),
    ]

    download_calls: list[dict] = []

    def fake_download(**kwargs):
        download_calls.append(kwargs)
        req_tickers = kwargs["tickers"]
        if isinstance(req_tickers, str):
            req_tickers = [req_tickers]
        if req_tickers == ["^NSEI"]:
            return _make_daily_df("2026-12-11", 260, base_close=20000.0)
        return _make_batch_raw(
            {
                "AAA.NS": _make_daily_df("2026-12-11", 260, base_close=100.0),
                "BBB.NS": _make_daily_df("2026-12-11", 260, base_close=200.0),
            }
        )

    monkeypatch.setattr(fetcher_module.yf, "download", fake_download)
    monkeypatch.setattr(fetcher, "_fetch_latest_quotes", lambda syms: {})

    # 1. Cold DB: performs initial 2y backfill and persists to SQLite
    out1 = fetcher.fetch_universe(tickers)
    assert len(download_calls) == 2  # benchmark + 1 universe batch
    assert len(out1.ohlcv_by_symbol["AAA"]) == 260
    assert len(out1.ohlcv_by_symbol["BBB"]) == 260

    meta = repo.get_history_meta_map(["^NSEI", "AAA.NS", "BBB.NS"])
    assert meta["AAA.NS"]["bar_count"] == 260
    assert meta["AAA.NS"]["last_bar_date"] == "2026-12-11"
    assert meta["AAA.NS"]["full_backfill_at"] is not None

    # 2. Warm DB on next trading day (2026-12-14): should NOT call yf.download at all!
    download_calls.clear()

    def fake_latest_quotes(syms):
        res = {}
        for sym in syms:
            if sym == "^NSEI":
                res[sym] = {
                    "invalid": False,
                    "trade_date": "2026-12-14",
                    "prev_close": float(out1.benchmark_df["Close"].iloc[-1]),
                    "bar_df": _make_daily_df("2026-12-14", 1, base_close=20250.0),
                }
            elif sym == "AAA.NS":
                res[sym] = {
                    "invalid": False,
                    "trade_date": "2026-12-14",
                    "prev_close": float(out1.ohlcv_by_symbol["AAA"]["Close"].iloc[-1]),
                    "bar_df": _make_daily_df("2026-12-14", 1, base_close=245.0),
                }
            elif sym == "BBB.NS":
                res[sym] = {
                    "invalid": False,
                    "trade_date": "2026-12-14",
                    "prev_close": float(out1.ohlcv_by_symbol["BBB"]["Close"].iloc[-1]),
                    "bar_df": _make_daily_df("2026-12-14", 1, base_close=345.0),
                }
        return res

    monkeypatch.setattr(fetcher, "_fetch_latest_quotes", fake_latest_quotes)

    out2 = fetcher.fetch_universe(tickers)
    assert download_calls == []
    assert len(out2.ohlcv_by_symbol["AAA"]) == 261
    assert out2.ohlcv_by_symbol["AAA"].index[-1].strftime("%Y-%m-%d") == "2026-12-14"
    assert float(out2.ohlcv_by_symbol["AAA"]["Close"].iloc[-1]) == 245.0

    # Intraday re-fetch on same day updates 2026-12-14 in place without adding duplicate rows
    def fake_latest_quotes_intraday(syms):
        q = fake_latest_quotes(syms)
        if "AAA.NS" in q:
            q["AAA.NS"]["bar_df"] = _make_daily_df("2026-12-14", 1, base_close=251.25)
        return q

    monkeypatch.setattr(fetcher, "_fetch_latest_quotes", fake_latest_quotes_intraday)
    out3 = fetcher.fetch_universe(tickers)
    assert download_calls == []
    assert len(out3.ohlcv_by_symbol["AAA"]) == 261
    assert float(out3.ohlcv_by_symbol["AAA"]["Close"].iloc[-1]) == 251.25


def test_gap_sync_and_split_drift_trigger_minimal_downloads(tmp_path, monkeypatch):
    repo = WatchlistRepository(db_path=tmp_path / "gap_split.db")
    fetcher = MarketDataFetcher(batch_size=10, batch_delay=0.0, history_repo=repo)

    # Seed DB: ^NSEI up to 2026-12-11, GAP.NS stuck at 2026-12-08, SPLIT.NS at 2026-12-11 pre-split
    bench_hist = _make_daily_df("2026-12-11", 260, base_close=20000.0)
    gap_hist = _make_daily_df("2026-12-08", 257, base_close=100.0)
    split_hist = _make_daily_df("2026-12-11", 260, base_close=500.0)

    repo.upsert_ohlcv_batch(
        {"^NSEI": bench_hist, "GAP.NS": gap_hist, "SPLIT.NS": split_hist},
        full_backfill_tickers={"^NSEI", "GAP.NS", "SPLIT.NS"},
    )

    tickers = [
        UniverseTicker(symbol="GAP", yahoo_ticker="GAP.NS", name="Gap Co"),
        UniverseTicker(symbol="SPLIT", yahoo_ticker="SPLIT.NS", name="Split Co"),
    ]

    download_calls: list[dict] = []

    def fake_download(**kwargs):
        download_calls.append(kwargs)
        req_tickers = kwargs["tickers"]
        if isinstance(req_tickers, str):
            req_tickers = [req_tickers]
        if req_tickers == ["GAP.NS"]:
            assert kwargs.get("start") == "2026-12-07"
            return _make_daily_df("2026-12-14", 5, base_close=228.0)
        if req_tickers == ["SPLIT.NS"]:
            assert kwargs.get("period") == "2y"
            return _make_daily_df("2026-12-14", 261, base_close=100.0)
        raise AssertionError(f"Unexpected download: {kwargs}")

    def fake_quotes(syms):
        return {
            "^NSEI": {
                "invalid": False,
                "trade_date": "2026-12-14",
                "prev_close": float(bench_hist["Close"].iloc[-1]),
                "bar_df": _make_daily_df("2026-12-14", 1, base_close=20250.0),
            },
            "GAP.NS": {
                "invalid": False,
                "trade_date": "2026-12-14",
                "prev_close": 229.0,
                "bar_df": _make_daily_df("2026-12-14", 1, base_close=230.0),
            },
            "SPLIT.NS": {
                "invalid": False,
                "trade_date": "2026-12-14",
                # 5:1 split -> prev_close ~126 vs stored 629.5 (>3% drift)
                "prev_close": 126.0,
                "bar_df": _make_daily_df("2026-12-14", 1, base_close=127.0),
            },
        }

    monkeypatch.setattr(fetcher_module.yf, "download", fake_download)
    monkeypatch.setattr(fetcher, "_fetch_latest_quotes", fake_quotes)

    out = fetcher.fetch_universe(tickers)
    assert len(download_calls) == 2
    assert out.ohlcv_by_symbol["GAP"].index[-1].strftime("%Y-%m-%d") == "2026-12-14"
    assert len(out.ohlcv_by_symbol["GAP"]) == 261
    # SPLIT.NS replaced stale 500-base rows with adjusted 100-base rows
    assert float(out.ohlcv_by_symbol["SPLIT"]["Close"].iloc[0]) == 100.0
    assert len(out.ohlcv_by_symbol["SPLIT"]) == 261


def test_fetch_single_history_uses_db_and_latest_quote(tmp_path, monkeypatch):
    repo = WatchlistRepository(db_path=tmp_path / "single.db")
    fetcher = MarketDataFetcher(cache_ttl_seconds=0.0, history_repo=repo)

    calls: list[dict] = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return _make_daily_df("2026-12-11", 250, base_close=300.0)

    monkeypatch.setattr(fetcher_module.yf, "download", fake_download)
    monkeypatch.setattr(fetcher, "_fetch_latest_quotes", lambda syms: {})

    df1 = fetcher.fetch_single_history("TCS.NS")
    assert df1 is not None and len(df1) == 250
    assert len(calls) == 1

    # Second call with expired RAM cache reads DB and only fetches latest quote
    calls.clear()
    monkeypatch.setattr(
        fetcher,
        "_fetch_latest_quotes",
        lambda syms: {
            "TCS.NS": {
                "invalid": False,
                "trade_date": "2026-12-14",
                "prev_close": float(df1["Close"].iloc[-1]),
                "bar_df": _make_daily_df("2026-12-14", 1, base_close=426.0),
            }
        },
    )

    df2 = fetcher.fetch_single_history("TCS.NS")
    assert calls == []
    assert df2 is not None and len(df2) == 251
    assert float(df2["Close"].iloc[-1]) == 426.0
