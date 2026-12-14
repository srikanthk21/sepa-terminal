"""Fundamental Growth screening layer (Quarterly Sales & EPS YoY, ROE, Market Cap)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from backend.models import LayerEvaluation, RuleEvaluation
from backend.screener.base import ScanContext, ScreeningLayer, StockSnapshot

logger = logging.getLogger(__name__)

REVENUE_ROWS = ("Total Revenue", "Operating Revenue")
EPS_ROWS = ("Diluted EPS", "Basic EPS")
NET_INCOME_ROWS = (
    "Net Income Common Stockholders",
    "Net Income",
    "Net Income From Continuing Operation Net Minority Interest",
)


def _extract_yoy_series_from_statement(
    stmt: Optional[pd.DataFrame],
    row_candidates: tuple[str, ...],
    max_quarters: int = 3,
) -> list[float]:
    """Compute newest-first YoY % growth series from quarterly_income_stmt (~365d matches)."""
    if stmt is None or stmt.empty or stmt.shape[1] < 2:
        return []

    cols = sorted(list(stmt.columns), reverse=True)
    matched_row = next((row for row in row_candidates if row in stmt.index), None)
    if matched_row is None:
        return []

    series: list[float] = []
    for curr_col in cols[:max_quarters]:
        curr_dt = pd.Timestamp(curr_col)
        yoy_col = None
        best_diff = 999
        for prev_col in cols:
            if prev_col == curr_col:
                continue
            delta = (curr_dt - pd.Timestamp(prev_col)).days
            if 315 <= delta <= 415 and abs(delta - 365) < best_diff:
                yoy_col = prev_col
                best_diff = abs(delta - 365)

        if yoy_col is None:
            continue

        try:
            curr = float(stmt.loc[matched_row, curr_col])
            prev = float(stmt.loc[matched_row, yoy_col])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(curr) and np.isfinite(prev)) or prev <= 0:
            continue
        series.append(round(((curr - prev) / abs(prev)) * 100.0, 2))

    return series


def _extract_yoy_from_statement(stmt: Optional[pd.DataFrame], row_candidates: tuple[str, ...]) -> Optional[float]:
    """Compute latest quarter YoY % growth from quarterly_income_stmt."""
    series = _extract_yoy_series_from_statement(stmt, row_candidates, max_quarters=1)
    return series[0] if series else None


def _assess_growth_acceleration(
    sales_series: list[float],
    eps_series: list[float],
) -> tuple[Optional[bool], Optional[bool], str, str]:
    """Evaluate multi-quarter YoY growth acceleration without blocking if history is short."""
    def _check_series(vals: list[float]) -> tuple[Optional[bool], bool]:
        if len(vals) >= 3:
            return (vals[0] > vals[1] > vals[2]), True
        if len(vals) == 2:
            return (vals[0] > vals[1]), False
        return None, False

    sales_acc, sales_2q = _check_series(sales_series)
    eps_acc, eps_2q = _check_series(eps_series)

    if sales_acc is None and eps_acc is None:
        return None, None, "N/A", "Informational: single-quarter history only (insufficient for YoY acceleration)."

    if (eps_acc and eps_2q) or (sales_acc and sales_2q):
        label = "2Q+ Accel"
    elif eps_acc or sales_acc:
        label = "1Q Accel"
    else:
        label = "Steady/Decel"

    parts = []
    if eps_series:
        parts.append(f"EPS YoY: {' → '.join(f'{v:+.1f}%' for v in reversed(eps_series))}")
    if sales_series:
        parts.append(f"Sales YoY: {' → '.join(f'{v:+.1f}%' for v in reversed(sales_series))}")
    return sales_acc, eps_acc, label, " | ".join(parts)


def _safe_float(value: Any) -> Optional[float]:
    try:
        val = float(value)
        return val if np.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def fetch_stock_fundamentals(yahoo_ticker: str) -> dict[str, Any]:
    """Fetch quarterly revenue/EPS YoY growth, ROE, and Market Cap with N/A resilience."""
    sales_yoy: Optional[float] = None
    eps_yoy: Optional[float] = None
    roe_pct: Optional[float] = None
    market_cap_cr: Optional[float] = None
    notes: list[str] = []
    sales_acc: Optional[bool] = None
    eps_acc: Optional[bool] = None
    accel_label = "N/A"
    accel_detail = "Informational: multi-quarter history unavailable."

    try:
        ticker = yf.Ticker(yahoo_ticker)
        try:
            q_stmt = ticker.quarterly_income_stmt
        except Exception as exc:  # noqa: BLE001
            q_stmt = None
            notes.append(f"quarterly_income_stmt error: {exc}")

        try:
            info = ticker.info or {}
        except Exception as exc:  # noqa: BLE001
            info = {}
            notes.append(f"info error: {exc}")

        sales_series = _extract_yoy_series_from_statement(q_stmt, REVENUE_ROWS, max_quarters=3)
        sales_yoy = sales_series[0] if sales_series else None
        if sales_yoy is None:
            raw_rev = _safe_float(info.get("revenueGrowth"))
            if raw_rev is not None:
                sales_yoy = round(raw_rev * 100.0, 2)

        eps_series = _extract_yoy_series_from_statement(q_stmt, EPS_ROWS, max_quarters=3)
        if not eps_series:
            eps_series = _extract_yoy_series_from_statement(q_stmt, NET_INCOME_ROWS, max_quarters=3)
        eps_yoy = eps_series[0] if eps_series else None
        if eps_yoy is None:
            raw_eps = _safe_float(info.get("earningsQuarterlyGrowth"))
            if raw_eps is not None:
                eps_yoy = round(raw_eps * 100.0, 2)

        sales_acc, eps_acc, accel_label, accel_detail = _assess_growth_acceleration(sales_series, eps_series)

        raw_roe = _safe_float(info.get("returnOnEquity"))
        if raw_roe is not None:
            roe_pct = round(raw_roe * 100.0, 2)

        raw_mcap = _safe_float(info.get("marketCap"))
        if raw_mcap is not None and raw_mcap > 0:
            market_cap_cr = round(raw_mcap / 1e7, 2)

    except Exception as exc:  # noqa: BLE001
        logger.warning("Fundamental fetch failed for %s: %s", yahoo_ticker, exc)
        notes.append(f"Fetch error: {exc}")

    return {
        "sales_growth_yoy_pct": sales_yoy,
        "eps_growth_yoy_pct": eps_yoy,
        "roe_pct": roe_pct,
        "market_cap_cr": market_cap_cr,
        "sales_accelerating": sales_acc,
        "eps_accelerating": eps_acc,
        "growth_acceleration": accel_label,
        "growth_acceleration_detail": accel_detail,
        "fundamental_notes": notes,
    }


def evaluate_fundamental_metrics(
    metrics: dict[str, Any],
    min_sales_growth_pct: float = 15.0,
    min_eps_growth_pct: float = 20.0,
) -> tuple[str, list[RuleEvaluation]]:
    """Compute pass/fail/na status and RuleEvaluation list from fetched fundamental metrics."""
    sales = metrics.get("sales_growth_yoy_pct")
    eps = metrics.get("eps_growth_yoy_pct")
    roe = metrics.get("roe_pct")
    mcap = metrics.get("market_cap_cr")

    sales_pass = sales is not None and sales >= min_sales_growth_pct
    eps_pass = eps is not None and eps >= min_eps_growth_pct

    # Explicit failure if any known metric is below threshold; "na" if incomplete without a known miss
    if (sales is not None and not sales_pass) or (eps is not None and not eps_pass):
        status = "fail"
    elif sales is None or eps is None:
        status = "na"
    else:
        status = "pass"

    rules = [
        RuleEvaluation(
            rule_id="FUND_1",
            name=f"Quarterly Sales Growth YoY >= {min_sales_growth_pct:.0f}%",
            passed=sales_pass,
            actual=sales if sales is not None else "N/A",
            target=f">= {min_sales_growth_pct:.0f}%",
            detail=f"{sales:+.2f}% YoY" if sales is not None else "N/A (missing quarterly sales)",
        ),
        RuleEvaluation(
            rule_id="FUND_2",
            name=f"Quarterly EPS / Income Growth YoY >= {min_eps_growth_pct:.0f}%",
            passed=eps_pass,
            actual=eps if eps is not None else "N/A",
            target=f">= {min_eps_growth_pct:.0f}%",
            detail=f"{eps:+.2f}% YoY" if eps is not None else "N/A (missing quarterly EPS/income)",
        ),
        RuleEvaluation(
            rule_id="FUND_3",
            name="Profitability & Size Context (ROE / Market Cap)",
            passed=True,
            actual=roe if roe is not None else "N/A",
            target="Informational",
            detail=(
                f"ROE: {roe:.2f}%" if roe is not None else "ROE: N/A"
            )
            + " | "
            + (f"MCap: ₹{mcap:,.0f} Cr" if mcap is not None else "MCap: N/A"),
        ),
        RuleEvaluation(
            rule_id="FUND_4",
            name="Growth Acceleration (Non-Blocking)",
            passed=True,
            actual=metrics.get("growth_acceleration") or "N/A",
            target="2+ consecutive accelerating YoY quarters",
            detail=metrics.get("growth_acceleration_detail")
            or "Informational: single-quarter history only (insufficient for YoY acceleration).",
        ),
    ]
    return status, rules


class FundamentalsLayer(ScreeningLayer):
    """Phase 2 layer fetching quarterly fundamentals only for Phase 1 survivors."""

    name = "fundamentals"

    def __init__(
        self,
        min_sales_growth_pct: float = 15.0,
        min_eps_growth_pct: float = 20.0,
        max_workers: int = 4,
    ) -> None:
        self.min_sales_growth_pct = min_sales_growth_pct
        self.min_eps_growth_pct = min_eps_growth_pct
        self.max_workers = max_workers

    def evaluate_universe(
        self,
        snapshots: dict[str, StockSnapshot],
        context: ScanContext,
    ) -> dict[str, LayerEvaluation]:
        if not snapshots:
            return {}

        fetched: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(snapshots))) as pool:
            future_map = {
                pool.submit(fetch_stock_fundamentals, snap.ticker.yahoo_ticker): symbol
                for symbol, snap in snapshots.items()
            }
            for future in as_completed(future_map):
                sym = future_map[future]
                try:
                    fetched[sym] = future.result()
                except Exception as exc:  # noqa: BLE001
                    fetched[sym] = {
                        "sales_growth_yoy_pct": None,
                        "eps_growth_yoy_pct": None,
                        "roe_pct": None,
                        "market_cap_cr": None,
                        "fundamental_notes": [f"Worker error: {exc}"],
                    }

        results: dict[str, LayerEvaluation] = {}
        for symbol, snap in snapshots.items():
            f_metrics = fetched.get(symbol, {})
            status, rules = evaluate_fundamental_metrics(
                f_metrics,
                min_sales_growth_pct=self.min_sales_growth_pct,
                min_eps_growth_pct=self.min_eps_growth_pct,
            )
            f_metrics["fundamental_status"] = status
            snap.metrics.update(f_metrics)

            results[symbol] = LayerEvaluation(
                layer_name=self.name,
                passed=(status == "pass"),
                score=f_metrics.get("eps_growth_yoy_pct"),
                rules=rules,
                metrics=f_metrics,
            )

        return results
