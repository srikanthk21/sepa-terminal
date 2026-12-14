"""Pydantic models for API payloads and modular screening outputs."""

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class UniverseId(str, Enum):
    NIFTY50 = "nifty50"
    NIFTY500 = "nifty500"


class UniverseMeta(BaseModel):
    id: UniverseId
    label: str
    count: int
    description: str


class UniverseTicker(BaseModel):
    symbol: str
    yahoo_ticker: str
    name: str
    industry: str = ""
    isin: str = ""


class ScanRequest(BaseModel):
    universe: UniverseId = UniverseId.NIFTY50
    liquidity_filter: bool = True
    min_turnover_cr: float = Field(default=10.0, ge=0.0)
    min_rs_rating: int = Field(default=70, ge=1, le=99)


class RuleEvaluation(BaseModel):
    rule_id: str
    name: str
    passed: bool
    actual: Any = None
    target: Any = None
    detail: str = ""


class LayerEvaluation(BaseModel):
    layer_name: str
    passed: bool
    score: Optional[float] = None
    rules: list[RuleEvaluation] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class WatchlistItem(BaseModel):
    symbol: str
    yahoo_ticker: str
    company_name: str
    industry: str = ""
    current_price: float
    rs_rating: int
    rs_raw_score: Optional[float] = None
    high_52w: float
    low_52w: float
    pct_above_52w_low: float
    pct_from_52w_high: float
    sma_50: float
    sma_150: float
    sma_200: float
    sma_200_21d_ago: float
    avg_turnover_20d_cr: float
    # Phase 2: VCP & Tightness metrics
    setup_status: str = "Developing"
    status_label: Optional[str] = None
    pattern_type: str = "Consolidation"
    contraction_status: Optional[str] = None
    base_ceiling_price: Optional[float] = None
    base_start_date: Optional[str] = None
    pivot_price: Optional[float] = None
    pct_from_pivot: Optional[float] = None
    stop_loss: Optional[float] = None
    stop_source: Optional[str] = None
    stop_anchor_time: Optional[str] = None
    stop_anchor_low: Optional[float] = None
    risk_pct: Optional[float] = None
    risk_passed: Optional[bool] = None
    ext_cmp_50sma_pct: Optional[float] = None
    ext_pivot_50sma_pct: Optional[float] = None
    ext_50sma_status: Optional[str] = None
    vol_dry_up_pct: Optional[float] = None
    pocket_dry_days: Optional[int] = None
    tight_right_side: Optional[bool] = None
    volume_dry_up: Optional[bool] = None
    progressive_contraction: Optional[bool] = None
    # Phase 2: Fundamental metrics (None rendered as N/A)
    sales_growth_yoy_pct: Optional[float] = None
    eps_growth_yoy_pct: Optional[float] = None
    roe_pct: Optional[float] = None
    market_cap_cr: Optional[float] = None
    fundamental_status: str = "na"  # pass | fail | na
    growth_acceleration: Optional[str] = None
    sales_accelerating: Optional[bool] = None
    eps_accelerating: Optional[bool] = None
    passed_all: bool = True
    layers: dict[str, LayerEvaluation] = Field(default_factory=dict)


class OhlcvBar(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    sma_50: Optional[float] = None
    sma_150: Optional[float] = None
    sma_200: Optional[float] = None


class StockHistoryResponse(BaseModel):
    symbol: str
    yahoo_ticker: str
    days: int
    bars: list[OhlcvBar]
    pivot_price: Optional[float] = None
    stop_loss: Optional[float] = None
    setup_status: Optional[str] = None
    pattern_type: Optional[str] = None
    base_ceiling_price: Optional[float] = None
    base_start_date: Optional[str] = None
    contractions: list[dict[str, Any]] = Field(default_factory=list)
    stop_source: Optional[str] = None
    stop_anchor_time: Optional[str] = None
    stop_anchor_low: Optional[float] = None


class LiveQuoteResponse(BaseModel):
    symbol: str
    yahoo_ticker: str
    company_name: str = ""
    industry: str = ""
    price: float
    day_open: float
    day_high: float
    day_low: float
    prev_close: Optional[float] = None
    change_pct: Optional[float] = None
    dcr_pct: float
    day_volume: float
    avg_volume_50d: float
    volume_multiple: float
    quote_timestamp: str
    is_intraday: bool
    source: str  # intraday_5m | daily_fallback
    note: Optional[str] = None
    # Optional SEPA / VCP context (populated for custom tickers when available)
    pivot_price: Optional[float] = None
    stop_loss: Optional[float] = None
    sma_50: Optional[float] = None
    sma_150: Optional[float] = None
    sma_200: Optional[float] = None
    rs_rating: Optional[int] = None
    sepa_passed: Optional[bool] = None
    tight_right_side: Optional[bool] = None
    setup_status: Optional[str] = None


class SkippedTicker(BaseModel):
    symbol: str
    yahoo_ticker: str
    reason: str


class ScanProgress(BaseModel):
    scan_id: str
    status: str  # queued | running | completed | failed
    universe: UniverseId
    stage: str
    processed_tickers: int = 0
    total_tickers: int = 0
    current_batch: int = 0
    total_batches: int = 0
    message: str = ""
    started_at: str
    error: Optional[str] = None


class ScanResultResponse(BaseModel):
    scan_id: str
    status: str
    universe: UniverseId
    universe_label: str
    started_at: str
    completed_at: Optional[str] = None
    benchmark_ticker: str
    liquidity_filter: bool
    min_turnover_cr: float
    min_rs_rating: int
    total_tickers: int
    valid_tickers: int
    skipped_count: int
    liquidity_passed_count: int
    qualifying_count: int
    watchlist: list[WatchlistItem] = Field(default_factory=list)
    skipped_tickers: list[SkippedTicker] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ScanSummary(BaseModel):
    scan_id: str
    universe: UniverseId
    universe_label: str
    started_at: str
    completed_at: Optional[str] = None
    status: str
    liquidity_filter: bool
    total_tickers: int
    qualifying_count: int
