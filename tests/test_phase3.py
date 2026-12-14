"""Backend tests for Phase 3 /api/quote/{ticker} endpoint and graceful fallbacks."""

from __future__ import annotations

from fastapi.testclient import TestClient

import backend.main as main_module
from backend.db.repository import WatchlistRepository


def test_quote_endpoint_with_stubbed_fetcher_and_static_engine(tmp_path, monkeypatch):
    test_repo = WatchlistRepository(db_path=tmp_path / "phase3.db")
    monkeypatch.setattr(main_module, "repo", test_repo)

    def _stub_live_quote(yahoo_ticker: str) -> dict:
        if yahoo_ticker == "MISSING.NS":
            raise ValueError("No quote or history data available for MISSING.NS")
        return {
            "daily_df": None,
            "price": 1020.0,
            "day_open": 1000.0,
            "day_high": 1025.0,
            "day_low": 995.0,
            "prev_close": 998.0,
            "change_pct": 2.2,
            "dcr_pct": 83.3,
            "day_volume": 3_000_000.0,
            "avg_volume_50d": 1_500_000.0,
            "volume_multiple": 2.0,
            "quote_timestamp": "2026-12-04T15:15:00+05:30",
            "is_intraday": True,
            "source": "intraday_5m",
            "note": "Stubbed 5m intraday tape.",
        }

    monkeypatch.setattr(main_module.pipeline.fetcher, "fetch_live_quote", _stub_live_quote)

    client = TestClient(main_module.app)

    resp = client.get("/api/quote/RELIANCE")
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "RELIANCE"
    assert data["yahoo_ticker"] == "RELIANCE.NS"
    assert data["price"] == 1020.0
    assert data["dcr_pct"] == 83.3
    assert data["volume_multiple"] == 2.0
    assert data["is_intraday"] is True

    # Missing ticker gracefully returns 404
    miss_resp = client.get("/api/quote/MISSING")
    assert miss_resp.status_code == 404

    # Static decisionEngine.js is served cleanly
    js_resp = client.get("/static/utils/decisionEngine.js")
    assert js_resp.status_code == 200
    assert "evaluateDecision" in js_resp.text
