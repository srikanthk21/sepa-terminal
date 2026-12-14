"""API and SQLite persistence integration tests using mocked market data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.data.fetcher import FetchOutput
from backend.db.repository import WatchlistRepository
from backend.models import UniverseTicker
from backend.screener.pipeline import ScreeningPipeline


class _StubFetcher:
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
            if idx == 0:
                out.errors_by_symbol[t.symbol] = "Simulated missing ticker"
                continue
            if idx <= 12:
                close = np.array([100.0] * 60 + [100.0 + i * (0.6 + idx * 0.02) for i in range(220)])
            else:
                close = np.array([300.0 - i * 0.2 for i in range(280)])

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
        if progress_cb:
            progress_cb(len(tickers), len(tickers), 1, 1, "Done")
        return out


def test_scan_persistence_and_csv_endpoints(tmp_path, monkeypatch):
    test_repo = WatchlistRepository(db_path=tmp_path / "test_sepa.db")
    test_pipeline = ScreeningPipeline(fetcher=_StubFetcher())

    monkeypatch.setattr(main_module, "repo", test_repo)
    monkeypatch.setattr(main_module, "pipeline", test_pipeline)

    client = TestClient(main_module.app)

    # Empty initially
    assert client.get("/api/watchlist/latest").json() is None

    # Trigger synchronous scan on nifty50
    resp = client.post(
        "/api/scan?sync=true",
        json={"universe": "nifty50", "liquidity_filter": True, "min_turnover_cr": 10.0, "min_rs_rating": 70},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["total_tickers"] == 50
    assert data["skipped_count"] == 1
    assert data["qualifying_count"] > 0

    # Latest watchlist endpoint returns persisted scan
    latest = client.get("/api/watchlist/latest").json()
    assert latest["scan_id"] == data["scan_id"]
    assert len(latest["watchlist"]) == data["qualifying_count"]

    # CSV export endpoint works
    csv_resp = client.get(f"/api/watchlist/{data['scan_id']}/csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "Symbol,Yahoo Ticker,Company Name" in csv_resp.text

    # Frontend HTML serves cleanly
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "Indian Market SEPA Terminal" in html_resp.text
    assert "Decision Cockpit" in html_resp.text
