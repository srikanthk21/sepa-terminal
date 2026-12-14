"""FastAPI application entrypoint and REST endpoints for the SEPA Stock Screener."""

from __future__ import annotations

import csv
import io
import math
import threading
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIR
from backend.data.fetcher import MarketDataFetcher
from backend.data.universe import list_universes, load_universe
from backend.db.repository import WatchlistRepository
from backend.models import (
    LiveQuoteResponse,
    OhlcvBar,
    ScanProgress,
    ScanRequest,
    ScanResultResponse,
    ScanSummary,
    StockHistoryResponse,
    UniverseId,
    UniverseMeta,
)
from backend.screener.indicators import compute_stock_indicators
from backend.screener.pipeline import ScreeningPipeline
from backend.screener.rules.vcp_detector import analyze_vcp

app = FastAPI(
    title="Indian Market SEPA Stock Screener",
    description="Phase 1 Watchlist Generator using Mark Minervini's 8-Point SEPA Trend Template",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

repo = WatchlistRepository()
pipeline = ScreeningPipeline(fetcher=MarketDataFetcher(history_repo=repo))

_scan_lock = threading.Lock()
_scan_progress: dict[str, ScanProgress] = {}


def _execute_scan_job(scan_id: str, request: ScanRequest) -> None:
    """Background worker that executes a scan and persists the result."""

    def on_stage(
        stage: str,
        processed: int,
        total: int,
        batch: int,
        total_batches: int,
        message: str,
    ) -> None:
        with _scan_lock:
            cur = _scan_progress.get(scan_id)
            if cur:
                cur.status = "running"
                cur.stage = stage
                cur.processed_tickers = processed
                cur.total_tickers = total
                cur.current_batch = batch
                cur.total_batches = total_batches
                cur.message = message

    try:
        result = pipeline.run(request, scan_id=scan_id, stage_cb=on_stage)
        repo.save_scan_result(result)
        with _scan_lock:
            cur = _scan_progress.get(scan_id)
            if cur:
                cur.status = "completed"
                cur.stage = "completed"
                cur.processed_tickers = result.total_tickers
                cur.total_tickers = result.total_tickers
                cur.message = (
                    f"Completed: {result.qualifying_count} stocks qualified out of "
                    f"{result.valid_tickers} valid tickers."
                )
    except Exception as exc:  # noqa: BLE001
        with _scan_lock:
            cur = _scan_progress.get(scan_id)
            if cur:
                cur.status = "failed"
                cur.stage = "failed"
                cur.error = str(exc)
                cur.message = f"Scan failed: {exc}"


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/universes", response_model=list[UniverseMeta])
def get_universes() -> list[UniverseMeta]:
    """List available NSE stock universes."""
    return list_universes()


@app.post("/api/scan")
def start_scan(
    request: ScanRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False, description="Set true to block until scan finishes."),
):
    """Start a SEPA watchlist scan (async by default for live UI progress, or sync=true)."""
    scan_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()

    if sync:
        result = pipeline.run(request, scan_id=scan_id)
        repo.save_scan_result(result)
        return result

    with _scan_lock:
        _scan_progress[scan_id] = ScanProgress(
            scan_id=scan_id,
            status="queued",
            universe=request.universe,
            stage="queued",
            message="Initializing scan...",
            started_at=now,
        )

    background_tasks.add_task(_execute_scan_job, scan_id, request)
    return _scan_progress[scan_id]


@app.get("/api/scan/status/{scan_id}", response_model=ScanProgress)
def get_scan_status(scan_id: str) -> ScanProgress:
    """Poll live progress of a running or recently completed scan."""
    with _scan_lock:
        prog = _scan_progress.get(scan_id)
        if prog is not None:
            return prog

    persisted = repo.get_scan_by_id(scan_id)
    if persisted is not None:
        return ScanProgress(
            scan_id=persisted.scan_id,
            status=persisted.status,
            universe=persisted.universe,
            stage="completed",
            processed_tickers=persisted.total_tickers,
            total_tickers=persisted.total_tickers,
            current_batch=1,
            total_batches=1,
            message=f"Completed: {persisted.qualifying_count} stocks qualified.",
            started_at=persisted.started_at,
        )

    raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found")


@app.get("/api/scan/{scan_id}", response_model=ScanResultResponse)
def get_scan_result(scan_id: str) -> ScanResultResponse:
    """Fetch full persisted results for a completed scan ID."""
    result = repo.get_scan_by_id(scan_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Completed scan '{scan_id}' not found")
    return result


@app.get("/api/watchlist/latest", response_model=Optional[ScanResultResponse])
def get_latest_watchlist(
    universe: Optional[UniverseId] = Query(default=None, description="Optional universe filter"),
) -> Optional[ScanResultResponse]:
    """Return the latest saved SEPA watchlist run from SQLite."""
    return repo.get_latest_watchlist(universe=universe)


@app.get("/api/scans/history", response_model=list[ScanSummary])
def get_scan_history(limit: int = Query(default=10, ge=1, le=50)) -> list[ScanSummary]:
    """Return recent scan run summaries."""
    return repo.list_recent_scans(limit=limit)


@app.get("/api/watchlist/{scan_id}/csv")
def export_watchlist_csv(scan_id: str) -> Response:
    """Download a persisted scan's qualifying watchlist as CSV."""
    result = repo.get_scan_by_id(scan_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Symbol",
            "Yahoo Ticker",
            "Company Name",
            "Industry",
            "Current Price (INR)",
            "RS Rating",
            "% Above 52W Low",
            "% From 52W High",
            "52W Low",
            "52W High",
            "50 SMA",
            "150 SMA",
            "200 SMA",
            "200 SMA (21D Ago)",
            "20D Avg Turnover (INR Cr)",
            "Setup Status",
            "Pivot (INR)",
            "% From Pivot",
            "Stop Loss (INR)",
            "Risk %",
            "Vol Dry-Up %",
            "Sales Growth YoY %",
            "EPS Growth YoY %",
            "ROE %",
            "Market Cap (INR Cr)",
            "Fundamental Status",
        ]
    )
    for item in result.watchlist:
        writer.writerow(
            [
                item.symbol,
                item.yahoo_ticker,
                item.company_name,
                item.industry,
                f"{item.current_price:.2f}",
                item.rs_rating,
                f"{item.pct_above_52w_low:.2f}",
                f"{item.pct_from_52w_high:.2f}",
                f"{item.low_52w:.2f}",
                f"{item.high_52w:.2f}",
                f"{item.sma_50:.2f}",
                f"{item.sma_150:.2f}",
                f"{item.sma_200:.2f}",
                f"{item.sma_200_21d_ago:.2f}",
                f"{item.avg_turnover_20d_cr:.2f}",
                item.setup_status,
                "" if item.pivot_price is None else f"{item.pivot_price:.2f}",
                "" if item.pct_from_pivot is None else f"{item.pct_from_pivot:.2f}",
                "" if item.stop_loss is None else f"{item.stop_loss:.2f}",
                "" if item.risk_pct is None else f"{item.risk_pct:.2f}",
                "" if item.vol_dry_up_pct is None else f"{item.vol_dry_up_pct:.2f}",
                "" if item.sales_growth_yoy_pct is None else f"{item.sales_growth_yoy_pct:.2f}",
                "" if item.eps_growth_yoy_pct is None else f"{item.eps_growth_yoy_pct:.2f}",
                "" if item.roe_pct is None else f"{item.roe_pct:.2f}",
                "" if item.market_cap_cr is None else f"{item.market_cap_cr:.2f}",
                item.fundamental_status,
            ]
        )

    filename = f"sepa_watchlist_{result.universe.value}_{result.scan_id[:8]}.csv"
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/stock/{ticker}/history", response_model=StockHistoryResponse)
def get_stock_history(
    ticker: str,
    days: int = Query(default=150, ge=30, le=300),
    scan_id: Optional[str] = Query(default=None),
) -> StockHistoryResponse:
    """Return trailing daily OHLCV + 50/150/200 SMA values + Pivot/Stop levels for charting."""
    clean_symbol = ticker.strip().upper().removesuffix(".NS")
    yahoo_ticker = f"{clean_symbol}.NS"

    df = pipeline.fetcher.fetch_single_history(yahoo_ticker)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No price history found for {yahoo_ticker}")

    close = df["Close"].astype(float)
    df = df.copy()
    df["sma_50"] = close.rolling(window=50, min_periods=50).mean()
    df["sma_150"] = close.rolling(window=150, min_periods=150).mean()
    df["sma_200"] = close.rolling(window=200, min_periods=200).mean()

    pivot_price: Optional[float] = None
    stop_loss: Optional[float] = None
    setup_status: Optional[str] = None
    pattern_type: Optional[str] = None
    base_ceiling_price: Optional[float] = None
    base_start_date: Optional[str] = None
    contractions: list[dict] = []
    stop_source: Optional[str] = None
    stop_anchor_time: Optional[str] = None
    stop_anchor_low: Optional[float] = None

    scan_ref = repo.get_scan_by_id(scan_id) if scan_id else repo.get_latest_watchlist()
    if scan_ref:
        match = next((x for x in scan_ref.watchlist if x.symbol == clean_symbol), None)
        if match:
            pivot_price = match.pivot_price
            stop_loss = match.stop_loss
            setup_status = match.setup_status
            vcp_layer = match.layers.get("vcp")
            vcp_metrics = vcp_layer.metrics if vcp_layer else {}
            if "contractions" in vcp_metrics:
                pattern_type = vcp_metrics.get("pattern_type")
                base_ceiling_price = vcp_metrics.get("base_ceiling_price")
                base_start_date = vcp_metrics.get("base_start_date")
                contractions = vcp_metrics.get("contractions") or []
                stop_source = vcp_metrics.get("stop_source")
                stop_anchor_time = vcp_metrics.get("stop_anchor_time")
                stop_anchor_low = vcp_metrics.get("stop_anchor_low")

    if pivot_price is None or stop_loss is None or pattern_type is None:
        latest_sma50 = float(df["sma_50"].iloc[-1]) if df["sma_50"].notna().iloc[-1] else float(close.iloc[-1])
        vcp = analyze_vcp(df, sma_50=latest_sma50)
        if pivot_price is None:
            pivot_price = vcp["pivot_price"]
        if stop_loss is None:
            stop_loss = vcp["stop_loss"]
        if setup_status is None:
            setup_status = vcp["setup_status"]
        if pattern_type is None:
            pattern_type = vcp["pattern_type"]
            base_ceiling_price = vcp["base_ceiling_price"]
            base_start_date = vcp["base_start_date"]
            contractions = vcp["contractions"]
            stop_source = vcp["stop_source"]
            stop_anchor_time = vcp["stop_anchor_time"]
            stop_anchor_low = vcp["stop_anchor_low"]

    tail_df = df.tail(days)
    bars: list[OhlcvBar] = []
    for idx, row in tail_df.iterrows():
        bars.append(
            OhlcvBar(
                time=idx.strftime("%Y-%m-%d"),
                open=round(float(row["Open"]), 2),
                high=round(float(row["High"]), 2),
                low=round(float(row["Low"]), 2),
                close=round(float(row["Close"]), 2),
                volume=float(row["Volume"]),
                sma_50=None if math.isnan(row["sma_50"]) else round(float(row["sma_50"]), 2),
                sma_150=None if math.isnan(row["sma_150"]) else round(float(row["sma_150"]), 2),
                sma_200=None if math.isnan(row["sma_200"]) else round(float(row["sma_200"]), 2),
            )
        )

    return StockHistoryResponse(
        symbol=clean_symbol,
        yahoo_ticker=yahoo_ticker,
        days=len(bars),
        bars=bars,
        pivot_price=pivot_price,
        stop_loss=stop_loss,
        setup_status=setup_status,
        pattern_type=pattern_type,
        base_ceiling_price=base_ceiling_price,
        base_start_date=base_start_date,
        contractions=contractions,
        stop_source=stop_source,
        stop_anchor_time=stop_anchor_time,
        stop_anchor_low=stop_anchor_low,
    )


def _lookup_universe_meta(symbol: str) -> tuple[str, str]:
    """Lookup company name and industry from configured universes if present."""
    for uid in (UniverseId.NIFTY500, UniverseId.NIFTY50):
        try:
            for item in load_universe(uid):
                if item.symbol == symbol:
                    return item.name, item.industry
        except Exception:  # noqa: BLE001
            continue
    return symbol, ""


@app.get("/api/quote/{ticker}", response_model=LiveQuoteResponse)
def get_live_quote(
    ticker: str,
    scan_id: Optional[str] = Query(default=None),
) -> LiveQuoteResponse:
    """Return latest intraday/daily quote, DCR, volume pace vs 50D avg, and SEPA/VCP levels."""
    clean_symbol = ticker.strip().upper().removesuffix(".NS")
    yahoo_ticker = f"{clean_symbol}.NS"

    try:
        quote = pipeline.fetcher.fetch_live_quote(yahoo_ticker)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Quote fetch error for {yahoo_ticker}: {exc}") from exc

    company_name, industry = _lookup_universe_meta(clean_symbol)
    pivot_price: Optional[float] = None
    stop_loss: Optional[float] = None
    sma_50: Optional[float] = None
    sma_150: Optional[float] = None
    sma_200: Optional[float] = None
    rs_rating: Optional[int] = None
    sepa_passed: Optional[bool] = None
    tight_right_side: Optional[bool] = None
    setup_status: Optional[str] = None

    scan_ref = repo.get_scan_by_id(scan_id) if scan_id else repo.get_latest_watchlist()
    if scan_ref:
        match = next((x for x in scan_ref.watchlist if x.symbol == clean_symbol), None)
        if match:
            company_name = match.company_name or company_name
            industry = match.industry or industry
            pivot_price = match.pivot_price
            stop_loss = match.stop_loss
            sma_50 = match.sma_50
            sma_150 = match.sma_150
            sma_200 = match.sma_200
            rs_rating = match.rs_rating
            sepa_passed = True
            tight_right_side = match.tight_right_side
            setup_status = match.setup_status

    daily_df = quote.get("daily_df")
    if daily_df is not None and (pivot_price is None or stop_loss is None or sma_50 is None):
        ind_metrics, _err = compute_stock_indicators(daily_df)
        if ind_metrics is not None:
            sma_50 = ind_metrics["sma_50"]
            sma_150 = ind_metrics["sma_150"]
            sma_200 = ind_metrics["sma_200"]
            price_val = ind_metrics["current_price"]
            low_52w = ind_metrics["low_52w"]
            high_52w = ind_metrics["high_52w"]
            sepa_passed = (
                price_val > sma_150
                and price_val > sma_200
                and sma_150 > sma_200
                and ind_metrics["sma_200"] > ind_metrics["sma_200_21d_ago"]
                and sma_50 > sma_150
                and sma_50 > sma_200
                and price_val > sma_50
                and price_val >= 1.30 * low_52w
                and price_val >= 0.75 * high_52w
            )
            vcp = analyze_vcp(daily_df, sma_50=sma_50)
            pivot_price = vcp["pivot_price"]
            stop_loss = vcp["stop_loss"]
            tight_right_side = vcp["tight_right_side"]
            setup_status = vcp["setup_status"]

    return LiveQuoteResponse(
        symbol=clean_symbol,
        yahoo_ticker=yahoo_ticker,
        company_name=company_name,
        industry=industry,
        price=quote["price"],
        day_open=quote["day_open"],
        day_high=quote["day_high"],
        day_low=quote["day_low"],
        prev_close=quote["prev_close"],
        change_pct=quote["change_pct"],
        dcr_pct=quote["dcr_pct"],
        day_volume=quote["day_volume"],
        avg_volume_50d=quote["avg_volume_50d"],
        volume_multiple=quote["volume_multiple"],
        quote_timestamp=quote["quote_timestamp"],
        is_intraday=quote["is_intraday"],
        source=quote["source"],
        note=quote["note"],
        pivot_price=pivot_price,
        stop_loss=stop_loss,
        sma_50=sma_50,
        sma_150=sma_150,
        sma_200=sma_200,
        rs_rating=rs_rating,
        sepa_passed=sepa_passed,
        tight_right_side=tight_right_side,
        setup_status=setup_status,
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)
