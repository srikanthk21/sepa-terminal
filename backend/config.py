"""Application configuration for the SEPA Stock Screener."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_DIR = DATA_DIR / "universes"
FRONTEND_DIR = BASE_DIR / "frontend"
DB_PATH = DATA_DIR / "sepa_screener.db"

BENCHMARK_TICKER = "^NSEI"
HISTORY_PERIOD = "2y"

BATCH_SIZE = 25
BATCH_DELAY_SECONDS = 0.35
MAX_DOWNLOAD_RETRIES = 2

DEFAULT_MIN_TURNOVER_CR = 10.0
DEFAULT_MIN_RS_RATING = 70
MIN_HISTORY_BARS = 222  # 200-day SMA + 21 trading days lookback for upward trend
TRADING_DAYS_52W = 252
TRADING_DAYS_1M = 21


@dataclass(frozen=True)
class Phase2Config:
    """Centralized tunable thresholds for Phase 2 VCP, Risk, Extension, VDU, and Status."""

    # 1. Single-base segmentation & pattern classification
    vcp_lookback_bars: int = 120
    swing_min_retrace_pct: float = 2.0
    min_contraction_depth_pct: float = 1.5
    breakout_reset_pct: float = 10.0
    breakout_leg_surge_pct: float = 15.0
    max_peak_stepup_pct: float = 5.0
    horizontal_ceiling_tol_pct: float = 5.0
    ascending_max_pullback_pct: float = 20.0

    # 2. Strict progressive volatility contraction (monotonicity gate)
    strict_final_max_depth_pct: float = 6.0
    strict_final_vs_first_ratio: float = 0.50
    conditional_expansion_tolerance: float = 1.05
    conditional_final_max_depth_pct: float = 5.0
    tight_spread_threshold_pct: float = 8.0
    atr_short_window: int = 10
    atr_long_window: int = 40

    # 3. Structural stop-loss & risk engine
    stop_buffer_pct: float = 0.005
    min_pivot_risk_pct: float = 2.5
    min_stop_atr_multiple: float = 1.0
    fallback_stop_atr_multiple: float = 1.5
    atr_risk_window: int = 14
    max_pivot_risk_pct: float = 8.0

    # 4. 50 SMA extension filter
    ext_50sma_pass_pct: float = 12.0
    ext_50sma_caution_pct: float = 15.0

    # 5. Outlier-resistant Volume Dry-Up (VDU)
    vdu_baseline_window: int = 50
    vdu_threshold_pct: float = 75.0
    vdu_pocket_day_pct: float = 50.0
    vdu_min_pocket_days: int = 1

    # 6. Status badge state machine
    actionable_max_above_pivot_pct: float = 2.0
    actionable_min_below_pivot_pct: float = -0.5
    actionable_expanding_vol_mult: float = 1.2
    ready_min_below_pivot_pct: float = -4.0


PHASE2_CONFIG = Phase2Config()
