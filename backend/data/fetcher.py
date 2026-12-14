"""Batched + DB-backed incremental market data fetcher for NSE tickers and ^NSEI."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from yfinance.data import YfData

from backend.config import (
    BATCH_DELAY_SECONDS,
    BATCH_SIZE,
    BENCHMARK_TICKER,
    HISTORY_PERIOD,
    MAX_DOWNLOAD_RETRIES,
)
from backend.db.repository import WatchlistRepository
from backend.models import UniverseTicker

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, int, int, str], None]

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
YAHOO_QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
QUOTE_CHUNK_SIZE = 100
DEFAULT_NSE_TZ = ZoneInfo("Asia/Kolkata")
EMPTY_TICKER_RETRY_HOURS = 12.0


@dataclass
class FetchOutput:
    ohlcv_by_symbol: dict[str, pd.DataFrame] = field(default_factory=dict)
    benchmark_df: Optional[pd.DataFrame] = None
    errors_by_symbol: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _normalize_ohlcv_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Clean and validate a single-ticker OHLCV DataFrame."""
    if df is None or df.empty:
        return None

    clean = df.copy()
    if isinstance(clean.columns, pd.MultiIndex):
        # yfinance >=0.2.40 returns (Ticker, Price) or (Price, Ticker) MultiIndex even for 1 ticker
        lvl0 = set(clean.columns.get_level_values(0))
        lvl1 = set(clean.columns.get_level_values(1))
        if "Close" in lvl0:
            clean.columns = clean.columns.get_level_values(0)
        elif "Close" in lvl1:
            clean.columns = clean.columns.get_level_values(1)
        else:
            clean.columns = [col[0] if isinstance(col, tuple) else col for col in clean.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in clean.columns]
    if missing:
        return None

    clean = clean[list(REQUIRED_COLUMNS)].dropna(subset=["Close", "High", "Low"])
    clean["Volume"] = clean["Volume"].fillna(0.0)
    if clean.empty:
        return None

    clean = clean.sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    return clean


def _extract_ticker_df(raw: pd.DataFrame, yahoo_ticker: str, batch_size: int) -> Optional[pd.DataFrame]:
    """Extract a single ticker's DataFrame from yfinance batch output."""
    if raw is None or raw.empty:
        return None

    if not isinstance(raw.columns, pd.MultiIndex):
        return _normalize_ohlcv_df(raw) if batch_size == 1 else None

    level0 = raw.columns.get_level_values(0)
    level1 = raw.columns.get_level_values(1)

    if yahoo_ticker in level0:
        sub = raw[yahoo_ticker]
        return _normalize_ohlcv_df(sub)
    if yahoo_ticker in level1:
        sub = raw.xs(yahoo_ticker, axis=1, level=1)
        return _normalize_ohlcv_df(sub)

    return _normalize_ohlcv_df(raw) if batch_size == 1 else None


def _merge_ohlcv_frames(base_df: Optional[pd.DataFrame], new_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Merge historical and incremental OHLCV DataFrames, keeping newest bar per date."""
    if base_df is None or base_df.empty:
        return _normalize_ohlcv_df(new_df) if new_df is not None else None
    if new_df is None or new_df.empty:
        return _normalize_ohlcv_df(base_df)

    combined = pd.concat([base_df[list(REQUIRED_COLUMNS)], new_df[list(REQUIRED_COLUMNS)]])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def _finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        val = float(value)
        return val if math.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def _quote_item_to_bar(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Parse one Yahoo v7 quote entry into a normalized daily bar dict or invalid marker."""
    if item.get("quoteType") == "NONE":
        return {"invalid": True}

    close_p = _finite_float(item.get("regularMarketPrice"))
    ts = item.get("regularMarketTime")
    if close_p is None or close_p <= 0 or ts is None:
        return {"invalid": True}

    tz_name = item.get("exchangeTimezoneName") or "Asia/Kolkata"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        tz = DEFAULT_NSE_TZ

    trade_date = datetime.fromtimestamp(int(ts), tz=tz).strftime("%Y-%m-%d")
    open_p = _finite_float(item.get("regularMarketOpen"), close_p) or close_p
    high_p = _finite_float(item.get("regularMarketDayHigh"), max(open_p, close_p)) or max(open_p, close_p)
    low_p = _finite_float(item.get("regularMarketDayLow"), min(open_p, close_p)) or min(open_p, close_p)
    volume = _finite_float(item.get("regularMarketVolume"), 0.0)
    prev_close = _finite_float(item.get("regularMarketPreviousClose"))

    bar_df = pd.DataFrame(
        {
            "Open": [open_p],
            "High": [max(high_p, open_p, close_p)],
            "Low": [min(low_p, open_p, close_p)],
            "Close": [close_p],
            "Volume": [0.0 if volume is None else volume],
        },
        index=pd.to_datetime([trade_date]),
    )
    return {
        "invalid": False,
        "trade_date": trade_date,
        "prev_close": prev_close,
        "bar_df": bar_df,
    }


def _has_split_drift(
    db_df: pd.DataFrame,
    quote_date: str,
    yahoo_prev_close: Optional[float],
    threshold: float = 0.03,
) -> bool:
    """Detect >3% corporate-action adjustment drift between stored DB close and Yahoo prevClose."""
    if db_df.empty or yahoo_prev_close is None or yahoo_prev_close <= 0:
        return False

    last_date = db_df.index[-1].strftime("%Y-%m-%d")
    if last_date == quote_date:
        if len(db_df) < 2:
            return False
        db_prev = float(db_df["Close"].iloc[-2])
    elif last_date < quote_date:
        db_prev = float(db_df["Close"].iloc[-1])
    else:
        return False

    if not math.isfinite(db_prev) or db_prev <= 0:
        return False
    return abs(db_prev - yahoo_prev_close) / yahoo_prev_close > threshold


def _has_missing_trading_days(
    last_bar_date: str,
    quote_date: str,
    benchmark_df: Optional[pd.DataFrame],
) -> bool:
    """Check whether any trading days exist strictly between last_bar_date and quote_date."""
    if last_bar_date >= quote_date:
        return False

    if benchmark_df is not None and not benchmark_df.empty:
        bench_dates = [d.strftime("%Y-%m-%d") for d in benchmark_df.index]
        return any(last_bar_date < d < quote_date for d in bench_dates)

    try:
        gap_days = (date.fromisoformat(quote_date) - date.fromisoformat(last_bar_date)).days
        return gap_days > 3
    except ValueError:
        return True


def _is_recent_sync(synced_at_iso: Optional[str], max_age_hours: float) -> bool:
    if not synced_at_iso:
        return False
    try:
        ts = datetime.fromisoformat(synced_at_iso)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        return age < max_age_hours * 3600.0
    except ValueError:
        return False


def _download_with_retries(
    tickers: list[str],
    period: Optional[str] = HISTORY_PERIOD,
    start: Optional[str] = None,
    max_retries: int = MAX_DOWNLOAD_RETRIES,
) -> pd.DataFrame:
    """Download historical OHLCV from yfinance with simple exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "tickers": tickers if len(tickers) > 1 else tickers[0],
                "interval": "1d",
                "group_by": "ticker",
                "auto_adjust": True,
                "threads": len(tickers) > 1,
                "progress": False,
            }
            if start:
                kwargs["start"] = start
            else:
                kwargs["period"] = period or HISTORY_PERIOD

            df = yf.download(**kwargs)
            if df is not None and not df.empty:
                return df
        except Exception as exc:  # noqa: BLE001 - yfinance raises varied HTTP/parsing errors
            last_exc = exc
            logger.warning("yfinance download attempt %s failed for %s: %s", attempt + 1, tickers[:3], exc)

        if attempt < max_retries:
            time.sleep(0.8 * (2**attempt))

    if last_exc is not None:
        raise last_exc
    return pd.DataFrame()


class MarketDataFetcher:
    """Maintains daily OHLCV history in SQLite and fetches only latest/missing prices."""

    def __init__(
        self,
        batch_size: int = BATCH_SIZE,
        batch_delay: float = BATCH_DELAY_SECONDS,
        period: str = HISTORY_PERIOD,
        benchmark_ticker: str = BENCHMARK_TICKER,
        cache_ttl_seconds: float = 900.0,
        history_repo: Optional[WatchlistRepository] = None,
    ) -> None:
        self.batch_size = batch_size
        self.batch_delay = batch_delay
        self.period = period
        self.benchmark_ticker = benchmark_ticker
        self.cache_ttl_seconds = cache_ttl_seconds
        self.history_repo = history_repo if history_repo is not None else WatchlistRepository()
        self._history_cache: dict[str, tuple[float, pd.DataFrame]] = {}

    def _fetch_latest_quotes(self, yahoo_tickers: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch latest market bar for many tickers in 100-symbol batch quote requests."""
        if not yahoo_tickers:
            return {}

        unique = list(dict.fromkeys(yahoo_tickers))
        yf_data = YfData()
        quotes: dict[str, dict[str, Any]] = {}

        for start in range(0, len(unique), QUOTE_CHUNK_SIZE):
            chunk = unique[start : start + QUOTE_CHUNK_SIZE]
            try:
                payload = yf_data.get_raw_json(
                    YAHOO_QUOTE_URL,
                    params={"symbols": ",".join(chunk)},
                    timeout=15,
                )
                for item in payload.get("quoteResponse", {}).get("result", []):
                    sym = item.get("symbol")
                    if not sym:
                        continue
                    parsed = _quote_item_to_bar(item)
                    if parsed is not None:
                        quotes[sym] = parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batch latest-quote fetch failed for chunk starting %s: %s", chunk[:3], exc)

        return quotes

    def fetch_benchmark(self) -> tuple[Optional[pd.DataFrame], Optional[str]]:
        """Load benchmark history from DB and sync only the latest/missing bars."""
        meta = self.history_repo.get_history_meta_map([self.benchmark_ticker]).get(self.benchmark_ticker)
        db_df = self.history_repo.load_ohlcv_history(self.benchmark_ticker)

        has_full = (
            db_df is not None
            and len(db_df) >= 60
            and meta is not None
            and meta.get("full_backfill_at") is not None
            and meta.get("last_bar_date") is not None
        )

        if has_full:
            last_bar_date = meta["last_bar_date"]
            quotes = self._fetch_latest_quotes([self.benchmark_ticker])
            q = quotes.get(self.benchmark_ticker)
            if q and not q["invalid"] and not _has_split_drift(db_df, q["trade_date"], q["prev_close"]):
                try:
                    gap_days = (date.fromisoformat(q["trade_date"]) - date.fromisoformat(last_bar_date)).days
                except ValueError:
                    gap_days = 999

                if gap_days <= 3:
                    merged = _merge_ohlcv_frames(db_df, q["bar_df"])
                    self.history_repo.upsert_ohlcv_history(self.benchmark_ticker, q["bar_df"], full_backfill=False)
                    return merged, None

            # Multi-day gap or quote fallback: download only from last_bar_date onward
            try:
                start_dt = (date.fromisoformat(last_bar_date) - timedelta(days=1)).isoformat()
                inc_raw = _download_with_retries([self.benchmark_ticker], period=None, start=start_dt, max_retries=1)
                inc_df = _normalize_ohlcv_df(inc_raw)
                if inc_df is not None and not inc_df.empty:
                    merged = _merge_ohlcv_frames(db_df, inc_df)
                    self.history_repo.upsert_ohlcv_history(self.benchmark_ticker, inc_df, full_backfill=False)
                    return merged, None
            except Exception as exc:  # noqa: BLE001
                logger.warning("Incremental benchmark sync failed, using DB cache: %s", exc)
                return db_df, None

            return db_df, None

        # Initial 2y backfill for benchmark
        try:
            raw = _download_with_retries([self.benchmark_ticker], period=self.period)
            norm = _normalize_ohlcv_df(raw)
            if norm is None or len(norm) < 60:
                return None, f"Benchmark {self.benchmark_ticker} returned insufficient rows."
            self.history_repo.upsert_ohlcv_history(self.benchmark_ticker, norm, full_backfill=True)
            return norm, None
        except Exception as exc:  # noqa: BLE001
            return None, f"Failed to fetch benchmark {self.benchmark_ticker}: {exc}"

    def _download_batches(
        self,
        tickers: list[UniverseTicker],
        progress_cb: Optional[ProgressCallback],
        processed_offset: int,
        total_universe: int,
        period: Optional[str],
        start: Optional[str],
        full_backfill: bool,
        known_invalid: set[str],
        existing_dfs: dict[str, pd.DataFrame],
        errors_by_symbol: dict[str, str],
    ) -> dict[str, pd.DataFrame]:
        """Download OHLCV batches (2y backfill or incremental start-date range) and persist to DB."""
        if not tickers:
            return {}

        total_batches = (len(tickers) + self.batch_size - 1) // self.batch_size
        downloaded_by_yahoo: dict[str, pd.DataFrame] = {}
        processed = processed_offset

        for batch_idx in range(total_batches):
            batch = tickers[batch_idx * self.batch_size : (batch_idx + 1) * self.batch_size]
            yahoo_symbols = [t.yahoo_ticker for t in batch]

            if progress_cb:
                mode_label = "Backfilling history" if full_backfill else "Syncing gap"
                progress_cb(
                    processed,
                    total_universe,
                    batch_idx + 1,
                    total_batches,
                    f"{mode_label} batch {batch_idx + 1}/{total_batches} ({processed}/{total_universe} tickers)...",
                )

            batch_raw = pd.DataFrame()
            batch_error: Optional[str] = None
            try:
                batch_raw = _download_with_retries(yahoo_symbols, period=period, start=start)
            except Exception as exc:  # noqa: BLE001
                batch_error = str(exc)

            batch_to_save: dict[str, pd.DataFrame] = {}
            batch_errors: dict[str, str] = {}
            batch_full_set: set[str] = set()

            for item in batch:
                df = _extract_ticker_df(batch_raw, item.yahoo_ticker, len(batch))
                if df is not None:
                    merged = df if full_backfill else _merge_ohlcv_frames(existing_dfs.get(item.yahoo_ticker), df)
                    if merged is not None:
                        downloaded_by_yahoo[item.yahoo_ticker] = merged
                        batch_to_save[item.yahoo_ticker] = df
                        if full_backfill:
                            batch_full_set.add(item.yahoo_ticker)
                elif item.yahoo_ticker in known_invalid:
                    err = "No OHLCV data returned by Yahoo Finance (delisted, halted, or invalid ticker)"
                    errors_by_symbol[item.symbol] = err
                    batch_errors[item.yahoo_ticker] = err
                    if full_backfill:
                        batch_full_set.add(item.yahoo_ticker)
                else:
                    fallback_df, err = self._fetch_single_fallback(
                        item.yahoo_ticker,
                        batch_error,
                        period=period,
                        start=start,
                    )
                    if fallback_df is not None:
                        merged = (
                            fallback_df
                            if full_backfill
                            else _merge_ohlcv_frames(existing_dfs.get(item.yahoo_ticker), fallback_df)
                        )
                        if merged is not None:
                            downloaded_by_yahoo[item.yahoo_ticker] = merged
                            batch_to_save[item.yahoo_ticker] = fallback_df
                            if full_backfill:
                                batch_full_set.add(item.yahoo_ticker)
                    else:
                        if item.yahoo_ticker in existing_dfs and not full_backfill:
                            downloaded_by_yahoo[item.yahoo_ticker] = existing_dfs[item.yahoo_ticker]
                        else:
                            errors_by_symbol[item.symbol] = err
                            batch_errors[item.yahoo_ticker] = err
                            if full_backfill:
                                batch_full_set.add(item.yahoo_ticker)

            self.history_repo.upsert_ohlcv_batch(
                batch_to_save,
                full_backfill_tickers=batch_full_set,
                errors_by_ticker=batch_errors,
            )

            processed += len(batch)
            if progress_cb:
                progress_cb(
                    processed,
                    total_universe,
                    batch_idx + 1,
                    total_batches,
                    f"Synced {processed}/{total_universe} tickers",
                )

            if batch_idx + 1 < total_batches and self.batch_delay > 0:
                time.sleep(self.batch_delay)

        return downloaded_by_yahoo

    def fetch_universe(
        self,
        tickers: list[UniverseTicker],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> FetchOutput:
        """Load historical data from DB and fetch only latest (or missing) market prices."""
        output = FetchOutput()
        total = len(tickers)
        if total == 0:
            return output

        if progress_cb:
            progress_cb(0, total, 0, 1, f"Syncing benchmark {self.benchmark_ticker}...")

        benchmark_df, bench_err = self.fetch_benchmark()
        output.benchmark_df = benchmark_df
        if bench_err:
            output.warnings.append(f"{bench_err} Falling back to absolute universe RS ranking.")

        all_yahoo = [t.yahoo_ticker for t in tickers]
        meta_map = self.history_repo.get_history_meta_map(all_yahoo)
        have_history_tickers: list[UniverseTicker] = []
        need_backfill: list[UniverseTicker] = []
        skipped_cached_empty: list[UniverseTicker] = []

        for item in tickers:
            meta = meta_map.get(item.yahoo_ticker)
            if meta and meta.get("full_backfill_at") and meta.get("bar_count", 0) > 0 and meta.get("last_bar_date"):
                have_history_tickers.append(item)
            elif (
                meta
                and meta.get("full_backfill_at")
                and meta.get("bar_count", 0) == 0
                and _is_recent_sync(meta.get("last_synced_at"), EMPTY_TICKER_RETRY_HOURS)
            ):
                skipped_cached_empty.append(item)
                output.errors_by_symbol[item.symbol] = (
                    meta.get("last_error")
                    or "No OHLCV data returned by Yahoo Finance (delisted, halted, or invalid ticker)"
                )
            else:
                need_backfill.append(item)

        db_dfs = self.history_repo.load_ohlcv_history_batch([t.yahoo_ticker for t in have_history_tickers])

        # Reclassify any ticker missing actual rows in ohlcv_history
        valid_history_tickers: list[UniverseTicker] = []
        for item in have_history_tickers:
            if item.yahoo_ticker in db_dfs and not db_dfs[item.yahoo_ticker].empty:
                valid_history_tickers.append(item)
            else:
                need_backfill.append(item)

        if progress_cb:
            progress_cb(
                len(skipped_cached_empty),
                total,
                1,
                1,
                f"Fetching latest prices for {len(valid_history_tickers)} cached tickers...",
            )

        # Fetch latest quotes in 100-ticker batches (also pre-checks backfill tickers for invalid symbols)
        quote_targets = [t.yahoo_ticker for t in valid_history_tickers] + [t.yahoo_ticker for t in need_backfill]
        quotes = self._fetch_latest_quotes(quote_targets)
        known_invalid = {sym for sym, q in quotes.items() if q.get("invalid")}

        incremental_bars_to_save: dict[str, pd.DataFrame] = {}
        need_gap_sync: list[UniverseTicker] = []
        gap_start_dates: list[str] = []
        processed = len(skipped_cached_empty)

        for item in valid_history_tickers:
            db_df = db_dfs[item.yahoo_ticker]
            last_bar_date = meta_map[item.yahoo_ticker]["last_bar_date"]
            q = quotes.get(item.yahoo_ticker)

            if q is not None and not q.get("invalid"):
                if _has_split_drift(db_df, q["trade_date"], q.get("prev_close")):
                    need_backfill.append(item)
                    continue

                if _has_missing_trading_days(last_bar_date, q["trade_date"], benchmark_df):
                    need_gap_sync.append(item)
                    gap_start_dates.append(last_bar_date)
                    continue

                merged = _merge_ohlcv_frames(db_df, q["bar_df"])
                if merged is not None:
                    output.ohlcv_by_symbol[item.symbol] = merged
                    self._history_cache[item.yahoo_ticker] = (time.monotonic(), merged)
                    incremental_bars_to_save[item.yahoo_ticker] = q["bar_df"]
                    processed += 1
                    continue

            if q is not None and q.get("invalid"):
                output.ohlcv_by_symbol[item.symbol] = db_df
                self._history_cache[item.yahoo_ticker] = (time.monotonic(), db_df)
                processed += 1
                continue

            # Quote response missed this symbol: fall back to incremental range download
            need_gap_sync.append(item)
            gap_start_dates.append(last_bar_date)

        if incremental_bars_to_save:
            self.history_repo.upsert_ohlcv_batch(incremental_bars_to_save)

        if progress_cb:
            progress_cb(
                processed,
                total,
                1,
                1,
                f"Updated latest prices for {processed}/{total} tickers",
            )

        # Fill multi-day gaps for tickers whose DB history is >1 trading session behind
        if need_gap_sync:
            earliest_gap = min(gap_start_dates)
            try:
                start_dt = (date.fromisoformat(earliest_gap) - timedelta(days=1)).isoformat()
            except ValueError:
                start_dt = None

            gap_results = self._download_batches(
                tickers=need_gap_sync,
                progress_cb=progress_cb,
                processed_offset=processed,
                total_universe=total,
                period=None if start_dt else "1mo",
                start=start_dt,
                full_backfill=False,
                known_invalid=known_invalid,
                existing_dfs=db_dfs,
                errors_by_symbol=output.errors_by_symbol,
            )
            for item in need_gap_sync:
                df = gap_results.get(item.yahoo_ticker)
                if df is not None:
                    output.ohlcv_by_symbol[item.symbol] = df
                    self._history_cache[item.yahoo_ticker] = (time.monotonic(), df)
            processed += len(need_gap_sync)

        # Initial 2y backfill (only runs for tickers not yet stored in DB or after a split)
        if need_backfill:
            backfill_results = self._download_batches(
                tickers=need_backfill,
                progress_cb=progress_cb,
                processed_offset=processed,
                total_universe=total,
                period=self.period,
                start=None,
                full_backfill=True,
                known_invalid=known_invalid,
                existing_dfs={},
                errors_by_symbol=output.errors_by_symbol,
            )
            for item in need_backfill:
                df = backfill_results.get(item.yahoo_ticker)
                if df is not None:
                    output.ohlcv_by_symbol[item.symbol] = df
                    self._history_cache[item.yahoo_ticker] = (time.monotonic(), df)

        return output

    def _fetch_single_fallback(
        self,
        yahoo_ticker: str,
        batch_error: Optional[str],
        period: Optional[str] = HISTORY_PERIOD,
        start: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], str]:
        try:
            raw = _download_with_retries([yahoo_ticker], period=period, start=start, max_retries=1)
            df = _normalize_ohlcv_df(raw)
            if df is not None:
                return df, ""
            return None, "No OHLCV data returned by Yahoo Finance (delisted, halted, or invalid ticker)"
        except Exception as exc:  # noqa: BLE001
            detail = batch_error or str(exc)
            return None, f"Download error: {detail}"

    def fetch_single_history(self, yahoo_ticker: str) -> Optional[pd.DataFrame]:
        """Load ticker OHLCV from DB (or backfill once) and sync only the latest bar."""
        cached = self._history_cache.get(yahoo_ticker)
        if cached is not None:
            ts, cached_df = cached
            if (time.monotonic() - ts) < self.cache_ttl_seconds:
                return cached_df

        meta = self.history_repo.get_history_meta_map([yahoo_ticker]).get(yahoo_ticker)
        db_df = self.history_repo.load_ohlcv_history(yahoo_ticker)

        if db_df is not None and not db_df.empty and meta and meta.get("full_backfill_at") and meta.get("last_bar_date"):
            last_bar_date = meta["last_bar_date"]
            quotes = self._fetch_latest_quotes([yahoo_ticker])
            q = quotes.get(yahoo_ticker)

            if q is not None and not q.get("invalid"):
                if not _has_split_drift(db_df, q["trade_date"], q.get("prev_close")):
                    try:
                        gap_days = (date.fromisoformat(q["trade_date"]) - date.fromisoformat(last_bar_date)).days
                    except ValueError:
                        gap_days = 999

                    if gap_days <= 3:
                        merged = _merge_ohlcv_frames(db_df, q["bar_df"])
                        if merged is not None:
                            self.history_repo.upsert_ohlcv_history(yahoo_ticker, q["bar_df"], full_backfill=False)
                            self._history_cache[yahoo_ticker] = (time.monotonic(), merged)
                            return merged

                    # Gap > 3 days: download only from last_bar_date onward
                    try:
                        start_dt = (date.fromisoformat(last_bar_date) - timedelta(days=1)).isoformat()
                        raw_inc = _download_with_retries([yahoo_ticker], period=None, start=start_dt, max_retries=1)
                        inc_df = _normalize_ohlcv_df(raw_inc)
                        if inc_df is not None:
                            merged = _merge_ohlcv_frames(db_df, inc_df)
                            if merged is not None:
                                self.history_repo.upsert_ohlcv_history(yahoo_ticker, inc_df, full_backfill=False)
                                self._history_cache[yahoo_ticker] = (time.monotonic(), merged)
                                return merged
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Single incremental sync failed for %s: %s", yahoo_ticker, exc)
                        return db_df

        # Cold cache / split refresh: download full 2y history once and persist to DB
        try:
            raw = _download_with_retries([yahoo_ticker], period=self.period, max_retries=1)
            df = _normalize_ohlcv_df(raw)
            if df is not None:
                self.history_repo.upsert_ohlcv_history(yahoo_ticker, df, full_backfill=True)
                self._history_cache[yahoo_ticker] = (time.monotonic(), df)
                return df
            if db_df is not None and not db_df.empty:
                return db_df
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Single history fetch failed for %s: %s", yahoo_ticker, exc)
            return db_df

    def fetch_live_quote(self, yahoo_ticker: str) -> dict:
        """Fetch latest intraday (5m) or daily fallback quote + 50D avg volume."""
        daily_df = self.fetch_single_history(yahoo_ticker)

        intraday_df: Optional[pd.DataFrame] = None
        intraday_err: Optional[str] = None
        try:
            raw_5m = yf.Ticker(yahoo_ticker).history(period="5d", interval="5m", auto_adjust=True)
            if raw_5m is not None and not raw_5m.empty:
                raw_5m = raw_5m.dropna(subset=["Close", "High", "Low"])
                if not raw_5m.empty:
                    intraday_df = raw_5m
        except Exception as exc:  # noqa: BLE001
            intraday_err = str(exc)
            logger.warning("Intraday 5m fetch failed for %s: %s", yahoo_ticker, exc)

        if (daily_df is None or daily_df.empty) and intraday_df is None:
            raise ValueError(f"No quote or history data available for {yahoo_ticker}")

        avg_volume_50d = 0.0
        prev_close: Optional[float] = None
        if daily_df is not None and not daily_df.empty:
            vol_series = daily_df["Volume"].astype(float)
            avg_volume_50d = float(vol_series.tail(50).mean()) if not vol_series.empty else 0.0
            if len(daily_df) >= 2:
                prev_close = float(daily_df["Close"].iloc[-2])

        if intraday_df is not None and not intraday_df.empty:
            latest_session_date = intraday_df.index[-1].date()
            session_bars = intraday_df[intraday_df.index.date == latest_session_date]
            price = float(session_bars["Close"].iloc[-1])
            day_open = float(session_bars["Open"].iloc[0])
            day_high = float(session_bars["High"].max())
            day_low = float(session_bars["Low"].min())
            intraday_vol = float(session_bars["Volume"].fillna(0.0).sum())

            # Use daily volume if 5m bar sum is 0 while daily bar for same date has volume
            day_volume = intraday_vol
            if day_volume <= 0 and daily_df is not None and not daily_df.empty:
                if daily_df.index[-1].date() == latest_session_date:
                    day_volume = float(daily_df["Volume"].iloc[-1])

            if daily_df is not None and not daily_df.empty:
                if daily_df.index[-1].date() < latest_session_date:
                    prev_close = float(daily_df["Close"].iloc[-1])
                elif len(daily_df) >= 2:
                    prev_close = float(daily_df["Close"].iloc[-2])

            quote_ts = session_bars.index[-1].isoformat()
            is_intraday = True
            source = "intraday_5m"
            note = "Latest 5m intraday tape from Yahoo Finance (may lag ~15 min)."
        else:
            assert daily_df is not None and not daily_df.empty
            last_row = daily_df.iloc[-1]
            price = float(last_row["Close"])
            day_open = float(last_row["Open"])
            day_high = float(last_row["High"])
            day_low = float(last_row["Low"])
            day_volume = float(last_row["Volume"])
            quote_ts = daily_df.index[-1].isoformat()
            is_intraday = False
            source = "daily_fallback"
            note = (
                f"Intraday 5m feed unavailable ({intraday_err}); using latest daily bar."
                if intraday_err
                else "Market closed or 5m intraday feed empty; using latest daily bar."
            )

        spread = day_high - day_low
        if spread > 0:
            dcr_pct = max(0.0, min(100.0, ((price - day_low) / spread) * 100.0))
        else:
            dcr_pct = 50.0

        vol_mult = (day_volume / avg_volume_50d) if avg_volume_50d > 0 else 1.0
        change_pct = ((price - prev_close) / prev_close) * 100.0 if prev_close and prev_close > 0 else None

        return {
            "daily_df": daily_df,
            "price": round(price, 2),
            "day_open": round(day_open, 2),
            "day_high": round(day_high, 2),
            "day_low": round(day_low, 2),
            "prev_close": None if prev_close is None else round(prev_close, 2),
            "change_pct": None if change_pct is None else round(change_pct, 2),
            "dcr_pct": round(dcr_pct, 1),
            "day_volume": day_volume,
            "avg_volume_50d": round(avg_volume_50d, 1),
            "volume_multiple": round(vol_mult, 2),
            "quote_timestamp": quote_ts,
            "is_intraday": is_intraday,
            "source": source,
            "note": note,
        }
