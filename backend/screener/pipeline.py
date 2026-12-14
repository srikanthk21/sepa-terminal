"""Modular screening pipeline orchestrating data fetch, indicators, and rule layers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional
from uuid import uuid4

from backend.config import BENCHMARK_TICKER
from backend.data.fetcher import MarketDataFetcher
from backend.data.universe import get_universe_label, load_universe
from backend.models import (
    ScanRequest,
    ScanResultResponse,
    SkippedTicker,
    WatchlistItem,
)
from backend.screener.base import ScanContext, ScreeningLayer, StockSnapshot
from backend.screener.indicators import compute_stock_indicators
from backend.screener.rules.fundamentals import FundamentalsLayer
from backend.screener.rules.liquidity import LiquidityLayer
from backend.screener.rules.sepa_trend import SepaTrendLayer
from backend.screener.rules.vcp_detector import VcpDetectorLayer

StageCallback = Callable[[str, int, int, int, int, str], None]


class ScreeningPipeline:
    """Composable multi-layer screening engine.

    Phase 1 layers run on all valid universe tickers.
    Phase 2 layers (VCP, Fundamentals) run ONLY on Phase 1 survivors for speed & rate-limit safety.
    """

    def __init__(
        self,
        fetcher: Optional[MarketDataFetcher] = None,
        layers: Optional[list[ScreeningLayer]] = None,
        phase2_layers: Optional[list[ScreeningLayer]] = None,
    ) -> None:
        self.fetcher = fetcher or MarketDataFetcher()
        self.layers: list[ScreeningLayer] = layers if layers is not None else [
            LiquidityLayer(),
            SepaTrendLayer(),
        ]
        self.phase2_layers: list[ScreeningLayer] = (
            phase2_layers
            if phase2_layers is not None
            else [
                VcpDetectorLayer(),
                FundamentalsLayer(),
            ]
        )

    def run(
        self,
        request: ScanRequest,
        scan_id: Optional[str] = None,
        stage_cb: Optional[StageCallback] = None,
    ) -> ScanResultResponse:
        """Execute a full screening pass for the requested universe and parameters."""
        sid = scan_id or str(uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        tickers = load_universe(request.universe)
        total = len(tickers)

        def report(stage: str, processed: int, tot: int, batch: int, tot_batches: int, msg: str) -> None:
            if stage_cb:
                stage_cb(stage, processed, tot, batch, tot_batches, msg)

        report("fetching", 0, total, 0, 1, "Starting market data download...")
        fetch_output = self.fetcher.fetch_universe(
            tickers,
            progress_cb=lambda p, t, b, tb, m: report("fetching", p, t, b, tb, m),
        )

        skipped: list[SkippedTicker] = []
        snapshots: dict[str, StockSnapshot] = {}

        report("calculating", total, total, 1, 1, "Calculating indicators & RS ratings...")
        for ticker in tickers:
            if ticker.symbol in fetch_output.errors_by_symbol:
                skipped.append(
                    SkippedTicker(
                        symbol=ticker.symbol,
                        yahoo_ticker=ticker.yahoo_ticker,
                        reason=fetch_output.errors_by_symbol[ticker.symbol],
                    )
                )
                continue

            df = fetch_output.ohlcv_by_symbol.get(ticker.symbol)
            metrics, reason = compute_stock_indicators(df, benchmark_df=fetch_output.benchmark_df)
            if metrics is None:
                skipped.append(
                    SkippedTicker(
                        symbol=ticker.symbol,
                        yahoo_ticker=ticker.yahoo_ticker,
                        reason=reason or "Insufficient data",
                    )
                )
                continue

            snapshots[ticker.symbol] = StockSnapshot(
                ticker=ticker,
                ohlcv=df,
                metrics=metrics,
            )

        context = ScanContext(
            liquidity_filter=request.liquidity_filter,
            min_turnover_cr=request.min_turnover_cr,
            min_rs_rating=request.min_rs_rating,
            benchmark_df=fetch_output.benchmark_df,
        )

        report("evaluating", total, total, 1, 1, "Evaluating SEPA Trend Template rules...")
        for layer in self.layers:
            layer_results = layer.evaluate_universe(snapshots, context)
            for symbol, layer_eval in layer_results.items():
                if symbol in snapshots:
                    snapshots[symbol].layers[layer.name] = layer_eval

        liquidity_passed_count = 0
        phase1_survivors: dict[str, StockSnapshot] = {}

        for symbol, snap in snapshots.items():
            liq_eval = snap.layers.get("liquidity")
            if liq_eval is None or liq_eval.passed:
                liquidity_passed_count += 1

            if all(layer_eval.passed for layer_eval in snap.layers.values()):
                phase1_survivors[symbol] = snap

        if phase1_survivors and self.phase2_layers:
            report(
                "phase2",
                total,
                total,
                1,
                1,
                f"Running VCP & Fundamentals on {len(phase1_survivors)} Phase 1 survivors...",
            )
            for layer in self.phase2_layers:
                layer_results = layer.evaluate_universe(phase1_survivors, context)
                for symbol, layer_eval in layer_results.items():
                    if symbol in phase1_survivors:
                        phase1_survivors[symbol].layers[layer.name] = layer_eval

        qualifying_items: list[WatchlistItem] = []
        for symbol, snap in phase1_survivors.items():
            m = snap.metrics
            qualifying_items.append(
                WatchlistItem(
                    symbol=snap.ticker.symbol,
                    yahoo_ticker=snap.ticker.yahoo_ticker,
                    company_name=snap.ticker.name,
                    industry=snap.ticker.industry,
                    current_price=m["current_price"],
                    rs_rating=int(m["rs_rating"]),
                    rs_raw_score=m.get("rs_raw_score"),
                    high_52w=m["high_52w"],
                    low_52w=m["low_52w"],
                    pct_above_52w_low=m["pct_above_52w_low"],
                    pct_from_52w_high=m["pct_from_52w_high"],
                    sma_50=m["sma_50"],
                    sma_150=m["sma_150"],
                    sma_200=m["sma_200"],
                    sma_200_21d_ago=m["sma_200_21d_ago"],
                    avg_turnover_20d_cr=m["avg_turnover_20d_cr"],
                    setup_status=m.get("setup_status", "Developing"),
                    status_label=m.get("status_label"),
                    pattern_type=m.get("pattern_type", "Consolidation"),
                    contraction_status=m.get("contraction_status"),
                    base_ceiling_price=m.get("base_ceiling_price"),
                    base_start_date=m.get("base_start_date"),
                    pivot_price=m.get("pivot_price"),
                    pct_from_pivot=m.get("pct_from_pivot"),
                    stop_loss=m.get("stop_loss"),
                    stop_source=m.get("stop_source"),
                    stop_anchor_time=m.get("stop_anchor_time"),
                    stop_anchor_low=m.get("stop_anchor_low"),
                    risk_pct=m.get("risk_pct"),
                    risk_passed=m.get("risk_passed"),
                    ext_cmp_50sma_pct=m.get("ext_cmp_50sma_pct"),
                    ext_pivot_50sma_pct=m.get("ext_pivot_50sma_pct"),
                    ext_50sma_status=m.get("ext_50sma_status"),
                    vol_dry_up_pct=m.get("vol_dry_up_pct"),
                    pocket_dry_days=m.get("pocket_dry_days"),
                    tight_right_side=m.get("tight_right_side"),
                    volume_dry_up=m.get("volume_dry_up"),
                    progressive_contraction=m.get("progressive_contraction"),
                    sales_growth_yoy_pct=m.get("sales_growth_yoy_pct"),
                    eps_growth_yoy_pct=m.get("eps_growth_yoy_pct"),
                    roe_pct=m.get("roe_pct"),
                    market_cap_cr=m.get("market_cap_cr"),
                    fundamental_status=m.get("fundamental_status", "na"),
                    growth_acceleration=m.get("growth_acceleration"),
                    sales_accelerating=m.get("sales_accelerating"),
                    eps_accelerating=m.get("eps_accelerating"),
                    passed_all=True,
                    layers=snap.layers,
                )
            )

        qualifying_items.sort(key=lambda x: (-x.rs_rating, -x.pct_from_52w_high, x.symbol))
        completed_at = datetime.now(timezone.utc).isoformat()

        return ScanResultResponse(
            scan_id=sid,
            status="completed",
            universe=request.universe,
            universe_label=get_universe_label(request.universe),
            started_at=started_at,
            completed_at=completed_at,
            benchmark_ticker=BENCHMARK_TICKER,
            liquidity_filter=request.liquidity_filter,
            min_turnover_cr=request.min_turnover_cr,
            min_rs_rating=request.min_rs_rating,
            total_tickers=total,
            valid_tickers=len(snapshots),
            skipped_count=len(skipped),
            liquidity_passed_count=liquidity_passed_count,
            qualifying_count=len(qualifying_items),
            watchlist=qualifying_items,
            skipped_tickers=skipped,
            warnings=fetch_output.warnings,
        )
