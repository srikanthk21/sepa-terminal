"""SQLite persistence layer with extensible JSON columns for future screening layers."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

from backend.config import DB_PATH
from backend.data.universe import get_universe_label
from backend.models import (
    LayerEvaluation,
    ScanResultResponse,
    ScanSummary,
    SkippedTicker,
    UniverseId,
    WatchlistItem,
)


class WatchlistRepository:
    """Persists scan runs and generated watchlists in SQLite."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scan_runs (
                    scan_id TEXT PRIMARY KEY,
                    universe TEXT NOT NULL,
                    universe_label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    benchmark_ticker TEXT NOT NULL,
                    liquidity_filter INTEGER NOT NULL,
                    min_turnover_cr REAL NOT NULL,
                    min_rs_rating INTEGER NOT NULL,
                    total_tickers INTEGER NOT NULL,
                    valid_tickers INTEGER NOT NULL,
                    skipped_count INTEGER NOT NULL,
                    liquidity_passed_count INTEGER NOT NULL,
                    qualifying_count INTEGER NOT NULL,
                    skipped_tickers_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    config_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_scan_runs_completed
                    ON scan_runs (universe, completed_at DESC);

                CREATE TABLE IF NOT EXISTS watchlist_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    yahoo_ticker TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    industry TEXT NOT NULL DEFAULT '',
                    current_price REAL NOT NULL,
                    rs_rating INTEGER NOT NULL,
                    rs_raw_score REAL,
                    high_52w REAL NOT NULL,
                    low_52w REAL NOT NULL,
                    pct_above_52w_low REAL NOT NULL,
                    pct_from_52w_high REAL NOT NULL,
                    sma_50 REAL NOT NULL,
                    sma_150 REAL NOT NULL,
                    sma_200 REAL NOT NULL,
                    sma_200_21d_ago REAL NOT NULL,
                    avg_turnover_20d_cr REAL NOT NULL,
                    setup_status TEXT NOT NULL DEFAULT 'Loose',
                    pivot_price REAL,
                    pct_from_pivot REAL,
                    stop_loss REAL,
                    risk_pct REAL,
                    vol_dry_up_pct REAL,
                    tight_right_side INTEGER,
                    volume_dry_up INTEGER,
                    progressive_contraction INTEGER,
                    sales_growth_yoy_pct REAL,
                    eps_growth_yoy_pct REAL,
                    roe_pct REAL,
                    market_cap_cr REAL,
                    fundamental_status TEXT NOT NULL DEFAULT 'na',
                    passed_all INTEGER NOT NULL DEFAULT 1,
                    layer_results_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (scan_id) REFERENCES scan_runs(scan_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_watchlist_scan
                    ON watchlist_entries (scan_id, rs_rating DESC);

                CREATE TABLE IF NOT EXISTS ohlcv_history (
                    yahoo_ticker TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (yahoo_ticker, trade_date)
                );

                CREATE INDEX IF NOT EXISTS idx_ohlcv_ticker_date
                    ON ohlcv_history (yahoo_ticker, trade_date);

                CREATE TABLE IF NOT EXISTS ticker_history_meta (
                    yahoo_ticker TEXT PRIMARY KEY,
                    last_bar_date TEXT,
                    last_synced_at TEXT NOT NULL,
                    full_backfill_at TEXT,
                    bar_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                );
                """
            )
            # Auto-migrate existing Phase 1 databases cleanly
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(watchlist_entries)").fetchall()
            }
            phase2_migrations = {
                "setup_status": "TEXT NOT NULL DEFAULT 'Loose'",
                "pivot_price": "REAL",
                "pct_from_pivot": "REAL",
                "stop_loss": "REAL",
                "risk_pct": "REAL",
                "vol_dry_up_pct": "REAL",
                "tight_right_side": "INTEGER",
                "volume_dry_up": "INTEGER",
                "progressive_contraction": "INTEGER",
                "sales_growth_yoy_pct": "REAL",
                "eps_growth_yoy_pct": "REAL",
                "roe_pct": "REAL",
                "market_cap_cr": "REAL",
                "fundamental_status": "TEXT NOT NULL DEFAULT 'na'",
            }
            for col_name, col_def in phase2_migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE watchlist_entries ADD COLUMN {col_name} {col_def}")

    def save_scan_result(self, result: ScanResultResponse) -> None:
        """Persist a completed scan run and all qualifying watchlist items."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scan_runs (
                    scan_id, universe, universe_label, status, started_at, completed_at,
                    benchmark_ticker, liquidity_filter, min_turnover_cr, min_rs_rating,
                    total_tickers, valid_tickers, skipped_count, liquidity_passed_count,
                    qualifying_count, skipped_tickers_json, warnings_json, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.scan_id,
                    result.universe.value,
                    result.universe_label,
                    result.status,
                    result.started_at,
                    result.completed_at,
                    result.benchmark_ticker,
                    int(result.liquidity_filter),
                    result.min_turnover_cr,
                    result.min_rs_rating,
                    result.total_tickers,
                    result.valid_tickers,
                    result.skipped_count,
                    result.liquidity_passed_count,
                    result.qualifying_count,
                    json.dumps([s.model_dump() for s in result.skipped_tickers]),
                    json.dumps(result.warnings),
                    json.dumps({"phase": 2, "layers": ["liquidity", "sepa_trend", "vcp", "fundamentals"]}),
                ),
            )

            conn.execute("DELETE FROM watchlist_entries WHERE scan_id = ?", (result.scan_id,))
            conn.executemany(
                """
                INSERT INTO watchlist_entries (
                    scan_id, symbol, yahoo_ticker, company_name, industry,
                    current_price, rs_rating, rs_raw_score, high_52w, low_52w,
                    pct_above_52w_low, pct_from_52w_high, sma_50, sma_150, sma_200,
                    sma_200_21d_ago, avg_turnover_20d_cr, setup_status, pivot_price,
                    pct_from_pivot, stop_loss, risk_pct, vol_dry_up_pct,
                    tight_right_side, volume_dry_up, progressive_contraction,
                    sales_growth_yoy_pct, eps_growth_yoy_pct, roe_pct, market_cap_cr,
                    fundamental_status, passed_all, layer_results_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        result.scan_id,
                        item.symbol,
                        item.yahoo_ticker,
                        item.company_name,
                        item.industry,
                        item.current_price,
                        item.rs_rating,
                        item.rs_raw_score,
                        item.high_52w,
                        item.low_52w,
                        item.pct_above_52w_low,
                        item.pct_from_52w_high,
                        item.sma_50,
                        item.sma_150,
                        item.sma_200,
                        item.sma_200_21d_ago,
                        item.avg_turnover_20d_cr,
                        item.setup_status,
                        item.pivot_price,
                        item.pct_from_pivot,
                        item.stop_loss,
                        item.risk_pct,
                        item.vol_dry_up_pct,
                        None if item.tight_right_side is None else int(item.tight_right_side),
                        None if item.volume_dry_up is None else int(item.volume_dry_up),
                        None if item.progressive_contraction is None else int(item.progressive_contraction),
                        item.sales_growth_yoy_pct,
                        item.eps_growth_yoy_pct,
                        item.roe_pct,
                        item.market_cap_cr,
                        item.fundamental_status,
                        int(item.passed_all),
                        json.dumps({k: v.model_dump() for k, v in item.layers.items()}),
                    )
                    for item in result.watchlist
                ],
            )

    def get_latest_watchlist(self, universe: Optional[UniverseId] = None) -> Optional[ScanResultResponse]:
        """Load the most recent completed scan run (optionally filtered by universe)."""
        with self._connect() as conn:
            if universe is not None:
                row = conn.execute(
                    """
                    SELECT * FROM scan_runs
                    WHERE status = 'completed' AND universe = ?
                    ORDER BY completed_at DESC, started_at DESC
                    LIMIT 1
                    """,
                    (universe.value,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM scan_runs
                    WHERE status = 'completed'
                    ORDER BY completed_at DESC, started_at DESC
                    LIMIT 1
                    """
                ).fetchone()

            if row is None:
                return None

            return self._hydrate_scan(conn, row)

    def get_scan_by_id(self, scan_id: str) -> Optional[ScanResultResponse]:
        """Fetch a persisted scan run by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM scan_runs WHERE scan_id = ?", (scan_id,)).fetchone()
            if row is None:
                return None
            return self._hydrate_scan(conn, row)

    def list_recent_scans(self, limit: int = 10) -> list[ScanSummary]:
        """List recent completed scan summaries."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT scan_id, universe, universe_label, started_at, completed_at, status,
                       liquidity_filter, total_tickers, qualifying_count
                FROM scan_runs
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                ScanSummary(
                    scan_id=r["scan_id"],
                    universe=UniverseId(r["universe"]),
                    universe_label=r["universe_label"],
                    started_at=r["started_at"],
                    completed_at=r["completed_at"],
                    status=r["status"],
                    liquidity_filter=bool(r["liquidity_filter"]),
                    total_tickers=r["total_tickers"],
                    qualifying_count=r["qualifying_count"],
                )
                for r in rows
            ]

    def _hydrate_scan(self, conn: sqlite3.Connection, row: sqlite3.Row) -> ScanResultResponse:
        entries = conn.execute(
            """
            SELECT * FROM watchlist_entries
            WHERE scan_id = ?
            ORDER BY rs_rating DESC, symbol ASC
            """,
            (row["scan_id"],),
        ).fetchall()

        watchlist: list[WatchlistItem] = []
        for entry in entries:
            raw_layers = json.loads(entry["layer_results_json"] or "{}")
            layers = {k: LayerEvaluation(**v) for k, v in raw_layers.items()}
            vcp_m = layers.get("vcp").metrics if layers.get("vcp") else {}
            fund_m = layers.get("fundamentals").metrics if layers.get("fundamentals") else {}
            watchlist.append(
                WatchlistItem(
                    symbol=entry["symbol"],
                    yahoo_ticker=entry["yahoo_ticker"],
                    company_name=entry["company_name"],
                    industry=entry["industry"],
                    current_price=entry["current_price"],
                    rs_rating=entry["rs_rating"],
                    rs_raw_score=entry["rs_raw_score"],
                    high_52w=entry["high_52w"],
                    low_52w=entry["low_52w"],
                    pct_above_52w_low=entry["pct_above_52w_low"],
                    pct_from_52w_high=entry["pct_from_52w_high"],
                    sma_50=entry["sma_50"],
                    sma_150=entry["sma_150"],
                    sma_200=entry["sma_200"],
                    sma_200_21d_ago=entry["sma_200_21d_ago"],
                    avg_turnover_20d_cr=entry["avg_turnover_20d_cr"],
                    setup_status=entry["setup_status"] or "Developing",
                    status_label=vcp_m.get("status_label"),
                    pattern_type=vcp_m.get("pattern_type", "Consolidation"),
                    contraction_status=vcp_m.get("contraction_status"),
                    base_ceiling_price=vcp_m.get("base_ceiling_price"),
                    base_start_date=vcp_m.get("base_start_date"),
                    pivot_price=entry["pivot_price"],
                    pct_from_pivot=entry["pct_from_pivot"],
                    stop_loss=entry["stop_loss"],
                    stop_source=vcp_m.get("stop_source"),
                    stop_anchor_time=vcp_m.get("stop_anchor_time"),
                    stop_anchor_low=vcp_m.get("stop_anchor_low"),
                    risk_pct=entry["risk_pct"],
                    risk_passed=vcp_m.get("risk_passed"),
                    ext_cmp_50sma_pct=vcp_m.get("ext_cmp_50sma_pct"),
                    ext_pivot_50sma_pct=vcp_m.get("ext_pivot_50sma_pct"),
                    ext_50sma_status=vcp_m.get("ext_50sma_status"),
                    vol_dry_up_pct=entry["vol_dry_up_pct"],
                    pocket_dry_days=vcp_m.get("pocket_dry_days"),
                    tight_right_side=None if entry["tight_right_side"] is None else bool(entry["tight_right_side"]),
                    volume_dry_up=None if entry["volume_dry_up"] is None else bool(entry["volume_dry_up"]),
                    progressive_contraction=(
                        None if entry["progressive_contraction"] is None else bool(entry["progressive_contraction"])
                    ),
                    sales_growth_yoy_pct=entry["sales_growth_yoy_pct"],
                    eps_growth_yoy_pct=entry["eps_growth_yoy_pct"],
                    roe_pct=entry["roe_pct"],
                    market_cap_cr=entry["market_cap_cr"],
                    fundamental_status=entry["fundamental_status"] or "na",
                    growth_acceleration=fund_m.get("growth_acceleration"),
                    sales_accelerating=fund_m.get("sales_accelerating"),
                    eps_accelerating=fund_m.get("eps_accelerating"),
                    passed_all=bool(entry["passed_all"]),
                    layers=layers,
                )
            )

        uid = UniverseId(row["universe"])
        skipped = [SkippedTicker(**s) for s in json.loads(row["skipped_tickers_json"] or "[]")]
        warnings = json.loads(row["warnings_json"] or "[]")

        return ScanResultResponse(
            scan_id=row["scan_id"],
            status=row["status"],
            universe=uid,
            universe_label=row["universe_label"] or get_universe_label(uid),
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            benchmark_ticker=row["benchmark_ticker"],
            liquidity_filter=bool(row["liquidity_filter"]),
            min_turnover_cr=row["min_turnover_cr"],
            min_rs_rating=row["min_rs_rating"],
            total_tickers=row["total_tickers"],
            valid_tickers=row["valid_tickers"],
            skipped_count=row["skipped_count"],
            liquidity_passed_count=row["liquidity_passed_count"],
            qualifying_count=row["qualifying_count"],
            watchlist=watchlist,
            skipped_tickers=skipped,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Historical daily OHLCV persistence & incremental sync metadata
    # ------------------------------------------------------------------
    @staticmethod
    def _df_to_ohlcv_rows(
        yahoo_ticker: str,
        df: Optional[pd.DataFrame],
    ) -> list[tuple[str, str, float, float, float, float, float]]:
        """Convert a normalized OHLCV DataFrame into deduplicated SQLite row tuples."""
        if df is None or df.empty:
            return []

        deduped: dict[str, tuple[str, str, float, float, float, float, float]] = {}
        for idx, row in df.iterrows():
            trade_date = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
            try:
                open_p = float(row["Open"])
                high_p = float(row["High"])
                low_p = float(row["Low"])
                close_p = float(row["Close"])
                vol_raw = row["Volume"]
                vol = 0.0 if vol_raw is None or pd.isna(vol_raw) else float(vol_raw)
            except (KeyError, TypeError, ValueError):
                continue

            if not all(math.isfinite(v) for v in (open_p, high_p, low_p, close_p)):
                continue
            if not math.isfinite(vol):
                vol = 0.0

            deduped[trade_date] = (yahoo_ticker, trade_date, open_p, high_p, low_p, close_p, vol)

        return list(deduped.values())

    @staticmethod
    def _rows_to_ohlcv_df(rows: list[tuple[str, float, float, float, float, float]]) -> Optional[pd.DataFrame]:
        """Build a sorted OHLCV DataFrame with DatetimeIndex from raw DB tuples."""
        if not rows:
            return None
        dates = pd.to_datetime([r[0] for r in rows])
        df = pd.DataFrame(
            {
                "Open": [r[1] for r in rows],
                "High": [r[2] for r in rows],
                "Low": [r[3] for r in rows],
                "Close": [r[4] for r in rows],
                "Volume": [r[5] for r in rows],
            },
            index=dates,
        )
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df

    def get_history_meta_map(self, yahoo_tickers: list[str]) -> dict[str, dict[str, Any]]:
        """Return sync metadata keyed by yahoo_ticker for all known tickers."""
        if not yahoo_tickers:
            return {}

        unique = list(dict.fromkeys(yahoo_tickers))
        result: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            for start in range(0, len(unique), 400):
                chunk = unique[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT yahoo_ticker, last_bar_date, last_synced_at,
                           full_backfill_at, bar_count, last_error
                    FROM ticker_history_meta
                    WHERE yahoo_ticker IN ({placeholders})
                    """,
                    chunk,
                ).fetchall()
                for row in rows:
                    result[row["yahoo_ticker"]] = {
                        "last_bar_date": row["last_bar_date"],
                        "last_synced_at": row["last_synced_at"],
                        "full_backfill_at": row["full_backfill_at"],
                        "bar_count": row["bar_count"],
                        "last_error": row["last_error"],
                    }
        return result

    def load_ohlcv_history(self, yahoo_ticker: str) -> Optional[pd.DataFrame]:
        """Load persisted daily OHLCV history for a single ticker."""
        return self.load_ohlcv_history_batch([yahoo_ticker]).get(yahoo_ticker)

    def load_ohlcv_history_batch(self, yahoo_tickers: list[str]) -> dict[str, pd.DataFrame]:
        """Load persisted daily OHLCV history for many tickers in chunked queries."""
        if not yahoo_tickers:
            return {}

        unique = list(dict.fromkeys(yahoo_tickers))
        grouped: dict[str, list[tuple[str, float, float, float, float, float]]] = {}

        with self._connect() as conn:
            for start in range(0, len(unique), 400):
                chunk = unique[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"""
                    SELECT yahoo_ticker, trade_date, open, high, low, close, volume
                    FROM ohlcv_history
                    WHERE yahoo_ticker IN ({placeholders})
                    ORDER BY yahoo_ticker ASC, trade_date ASC
                    """,
                    chunk,
                )
                for row in cur:
                    grouped.setdefault(row[0], []).append((row[1], row[2], row[3], row[4], row[5], row[6]))

        out: dict[str, pd.DataFrame] = {}
        for ticker, rows in grouped.items():
            df = self._rows_to_ohlcv_df(rows)
            if df is not None and not df.empty:
                out[ticker] = df
        return out

    def upsert_ohlcv_history(
        self,
        yahoo_ticker: str,
        df: Optional[pd.DataFrame],
        full_backfill: bool = False,
        error: Optional[str] = None,
    ) -> None:
        """Persist or incrementally update daily OHLCV bars for one ticker."""
        bars_by_ticker = {yahoo_ticker: df} if df is not None and not df.empty else {}
        full_set = {yahoo_ticker} if full_backfill else None
        err_map = {yahoo_ticker: error} if error is not None else None
        self.upsert_ohlcv_batch(bars_by_ticker, full_backfill_tickers=full_set, errors_by_ticker=err_map)

    def upsert_ohlcv_batch(
        self,
        bars_by_ticker: dict[str, pd.DataFrame],
        full_backfill_tickers: Optional[set[str]] = None,
        errors_by_ticker: Optional[dict[str, str]] = None,
    ) -> None:
        """Persist or incrementally update daily OHLCV bars and sync metadata in one transaction."""
        full_set = full_backfill_tickers or set()
        err_map = errors_by_ticker or {}
        touched = list(dict.fromkeys([*bars_by_ticker.keys(), *full_set, *err_map.keys()]))
        if not touched:
            return

        now_iso = datetime.now(timezone.utc).isoformat()
        all_rows: list[tuple[str, str, float, float, float, float, float]] = []
        for ticker, df in bars_by_ticker.items():
            all_rows.extend(self._df_to_ohlcv_rows(ticker, df))

        with self._connect() as conn:
            if full_set:
                full_list = list(full_set)
                for start in range(0, len(full_list), 400):
                    chunk = full_list[start : start + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(f"DELETE FROM ohlcv_history WHERE yahoo_ticker IN ({placeholders})", chunk)

            if all_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO ohlcv_history (
                        yahoo_ticker, trade_date, open, high, low, close, volume
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    all_rows,
                )

            existing_meta: dict[str, Optional[str]] = {}
            stats: dict[str, tuple[int, Optional[str]]] = {}
            for start in range(0, len(touched), 400):
                chunk = touched[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(
                    f"""
                    SELECT yahoo_ticker, full_backfill_at
                    FROM ticker_history_meta
                    WHERE yahoo_ticker IN ({placeholders})
                    """,
                    chunk,
                ):
                    existing_meta[row[0]] = row[1]

                for row in conn.execute(
                    f"""
                    SELECT yahoo_ticker, COUNT(*), MAX(trade_date)
                    FROM ohlcv_history
                    WHERE yahoo_ticker IN ({placeholders})
                    GROUP BY yahoo_ticker
                    """,
                    chunk,
                ):
                    stats[row[0]] = (int(row[1]), row[2])

            meta_rows = []
            for ticker in touched:
                bar_count, last_bar_date = stats.get(ticker, (0, None))
                prev_full = existing_meta.get(ticker)
                full_at = now_iso if ticker in full_set else prev_full
                last_err = err_map.get(ticker)
                meta_rows.append((ticker, last_bar_date, now_iso, full_at, bar_count, last_err))

            conn.executemany(
                """
                INSERT OR REPLACE INTO ticker_history_meta (
                    yahoo_ticker, last_bar_date, last_synced_at,
                    full_backfill_at, bar_count, last_error
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                meta_rows,
            )
