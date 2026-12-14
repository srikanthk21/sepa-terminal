"""Single-base VCP / Ascending Base detector, structural risk engine, and status state machine."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.config import PHASE2_CONFIG, Phase2Config
from backend.models import LayerEvaluation, RuleEvaluation
from backend.screener.base import ScanContext, ScreeningLayer, StockSnapshot


def _hl_spread_pct(df: pd.DataFrame) -> float:
    """High-Low percentage spread relative to window high."""
    if df.empty:
        return 0.0
    hi = float(df["High"].max())
    lo = float(df["Low"].min())
    if not np.isfinite(hi) or not np.isfinite(lo) or hi <= 0:
        return 0.0
    return ((hi - lo) / hi) * 100.0


def _true_range_series(df: pd.DataFrame) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    return pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _atr_value(df: pd.DataFrame, window: int) -> float:
    """Average True Range in price units."""
    if len(df) < 2:
        return 0.0
    atr = float(_true_range_series(df).tail(window).mean())
    return atr if np.isfinite(atr) and atr > 0 else 0.0


def _atr_pct(df: pd.DataFrame, window: int) -> float:
    """Average True Range as a percentage of latest close."""
    if len(df) < 2:
        return 0.0
    atr = _atr_value(df, window)
    last_close = float(df["Close"].astype(float).iloc[-1])
    if not np.isfinite(last_close) or last_close <= 0:
        return 0.0
    return (atr / last_close) * 100.0


def _format_bar_dates(index: pd.Index) -> list[str]:
    return [idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10] for idx in index]


def _extract_raw_swings(
    dates: list[str],
    highs: np.ndarray,
    lows: np.ndarray,
    min_retrace_pct: float,
    min_contraction_depth_pct: float,
) -> list[dict[str, Any]]:
    """Extract chronological peak-to-trough swings via ZigZag state machine."""
    n = len(highs)
    if n < 2:
        return []

    swings: list[dict[str, Any]] = []
    mode = "seek_peak"
    p_idx, p_val = 0, float(highs[0])
    t_idx, t_val = 0, float(lows[0])
    retrace_factor = 1.0 - (min_retrace_pct / 100.0)
    bounce_factor = 1.0 + (min_retrace_pct / 100.0)

    for i in range(1, n):
        hi = float(highs[i])
        lo = float(lows[i])
        if not (np.isfinite(hi) and np.isfinite(lo)):
            continue

        if mode == "seek_peak":
            if hi >= p_val:
                p_idx, p_val = i, hi
            elif p_val > 0 and lo <= p_val * retrace_factor + 1e-9:
                t_idx, t_val = i, lo
                mode = "seek_trough"
        else:
            if lo <= t_val:
                t_idx, t_val = i, lo
            elif t_val > 0 and hi >= t_val * bounce_factor - 1e-9:
                swings.append(
                    {
                        "peak_idx": p_idx,
                        "peak_time": dates[p_idx],
                        "peak_price": p_val,
                        "trough_idx": t_idx,
                        "trough_time": dates[t_idx],
                        "trough_low": t_val,
                    }
                )
                p_idx, p_val = i, hi
                mode = "seek_peak"

    if mode == "seek_trough" and t_idx > p_idx and p_val > 0:
        depth = ((p_val - t_val) / p_val) * 100.0
        if depth >= min_contraction_depth_pct - 1e-9:
            swings.append(
                {
                    "peak_idx": p_idx,
                    "peak_time": dates[p_idx],
                    "peak_price": p_val,
                    "trough_idx": t_idx,
                    "trough_time": dates[t_idx],
                    "trough_low": t_val,
                }
            )
    elif mode == "seek_peak" and p_idx < n - 1 and p_val > 0:
        sub_lows = lows[p_idx + 1 :]
        if len(sub_lows) > 0:
            rel_idx = int(np.argmin(sub_lows))
            min_idx = p_idx + 1 + rel_idx
            min_val = float(lows[min_idx])
            depth = ((p_val - min_val) / p_val) * 100.0
            if depth >= min_contraction_depth_pct - 1e-9:
                swings.append(
                    {
                        "peak_idx": p_idx,
                        "peak_time": dates[p_idx],
                        "peak_price": p_val,
                        "trough_idx": min_idx,
                        "trough_time": dates[min_idx],
                        "trough_low": min_val,
                    }
                )

    return swings


def _merge_continuing_pullbacks(swings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge failed lower-high bounces followed by lower lows into a single contraction."""
    if not swings:
        return []

    merged: list[dict[str, Any]] = [dict(swings[0])]
    for s in swings[1:]:
        prev = merged[-1]
        if s["peak_price"] <= prev["peak_price"] * 0.99 and s["trough_low"] <= prev["trough_low"]:
            prev["trough_idx"] = s["trough_idx"]
            prev["trough_time"] = s["trough_time"]
            prev["trough_low"] = s["trough_low"]
        else:
            merged.append(dict(s))

    for s in merged:
        s["depth_pct"] = round(((s["peak_price"] - s["trough_low"]) / s["peak_price"]) * 100.0, 2)
        s["duration_bars"] = max(1, int(s["trough_idx"] - s["peak_idx"]))
    return merged


def _isolate_active_base(
    swings: list[dict[str, Any]],
    cfg: Phase2Config,
) -> tuple[list[dict[str, Any]], str, float]:
    """Reset active base on major breakout legs and classify Classic VCP vs Ascending Base."""
    if not swings:
        return [], "Consolidation", 0.0

    # 1. Breakout reset: discard prior base whenever price breaks out above earlier ceiling
    start_idx = 0
    for i in range(1, len(swings)):
        prior_peaks = [swings[k]["peak_price"] for k in range(max(start_idx, i - 6), i)]
        prior_ceiling = max(prior_peaks)
        prev_trough = swings[i - 1]["trough_low"]
        cur_peak = swings[i]["peak_price"]

        above_prior_ceiling = ((cur_peak - prior_ceiling) / prior_ceiling) * 100.0 if prior_ceiling > 0 else 0.0
        surge_from_trough = ((cur_peak - prev_trough) / prev_trough) * 100.0 if prev_trough > 0 else 0.0

        if above_prior_ceiling > cfg.breakout_reset_pct or (
            surge_from_trough >= cfg.breakout_leg_surge_pct and above_prior_ceiling > cfg.max_peak_stepup_pct
        ):
            start_idx = i

    active = swings[start_idx:]
    if not active:
        return [], "Consolidation", 0.0

    max_peak = max(s["peak_price"] for s in active)
    first_peak = active[0]["peak_price"]

    # 2. Check for Ascending Base (higher highs >5% & rising lows, pullbacks <= 20%)
    has_stepup = len(active) >= 2 and (
        ((max_peak - first_peak) / first_peak) * 100.0 > cfg.max_peak_stepup_pct
        or any(
            ((active[k]["peak_price"] - active[k - 1]["peak_price"]) / active[k - 1]["peak_price"]) * 100.0
            > cfg.max_peak_stepup_pct
            for k in range(1, len(active))
        )
    )
    rising_lows = len(active) >= 2 and (
        active[-1]["trough_low"] > active[0]["trough_low"]
        and all(active[k]["trough_low"] >= active[k - 1]["trough_low"] * 0.99 for k in range(1, len(active)))
    )
    bounded_pullbacks = all(s["depth_pct"] <= cfg.ascending_max_pullback_pct for s in active)

    if has_stepup and rising_lows and bounded_pullbacks:
        pattern_type = "Ascending Base"
        base_ceiling = max_peak
    else:
        # Anchor Classic horizontal base to the first swing peak near the base ceiling
        tol_floor = max_peak * (1.0 - cfg.horizontal_ceiling_tol_pct / 100.0)
        ceiling_anchor_idx = 0
        for idx, s in enumerate(active):
            if s["peak_price"] >= tol_floor:
                ceiling_anchor_idx = idx
                break
        active = active[ceiling_anchor_idx:]
        max_peak = max(s["peak_price"] for s in active)
        base_ceiling = max_peak

        peaks_horizontal = all(
            abs(s["peak_price"] - base_ceiling) / base_ceiling * 100.0 <= cfg.horizontal_ceiling_tol_pct
            for s in active
        )
        if len(active) >= 2 and peaks_horizontal:
            pattern_type = "Classic VCP"
        else:
            pattern_type = "Consolidation"

    labeled: list[dict[str, Any]] = []
    for idx, s in enumerate(active, start=1):
        entry = dict(s)
        entry["id"] = f"T{idx}"
        entry["peak_price"] = round(float(s["peak_price"]), 2)
        entry["trough_low"] = round(float(s["trough_low"]), 2)
        labeled.append(entry)

    return labeled, pattern_type, round(float(base_ceiling), 2)


def _evaluate_monotonicity(
    contractions: list[dict[str, Any]],
    cfg: Phase2Config,
) -> tuple[str, bool, int, str]:
    """Evaluate strict step-by-step volatility contraction across T1 -> Tn."""
    depths = [float(c["depth_pct"]) for c in contractions]
    if len(depths) < 2:
        return "fail", False, 0, "Fewer than 2 active-base contractions"

    t1 = depths[0]
    t_last = depths[-1]
    strict_steps = sum(1 for i in range(1, len(depths)) if depths[i] < depths[i - 1])
    strict_monotonic = strict_steps == len(depths) - 1
    within_cond_tol = all(
        depths[i] <= depths[i - 1] * cfg.conditional_expansion_tolerance for i in range(1, len(depths))
    )

    # Identify worst expansion step for clear diagnostics
    max_expansion_pct = 0.0
    worst_pair = ""
    for i in range(1, len(depths)):
        if depths[i - 1] > 0:
            rel_chg = ((depths[i] - depths[i - 1]) / depths[i - 1]) * 100.0
            if rel_chg > max_expansion_pct:
                max_expansion_pct = rel_chg
                worst_pair = f"T{i} {depths[i - 1]:.1f}% → T{i + 1} {depths[i]:.1f}% (+{rel_chg:.1f}%)"

    strict_pass = (
        strict_monotonic
        and t_last <= cfg.strict_final_vs_first_ratio * t1
        and t_last <= cfg.strict_final_max_depth_pct
    )
    if strict_pass:
        return "pass", True, strict_steps, f"Strict monotonic contraction ({' → '.join(f'{d:.1f}%' for d in depths)})"

    cond_pass = (
        within_cond_tol
        and t_last < cfg.strict_final_vs_first_ratio * t1
        and t_last <= cfg.conditional_final_max_depth_pct
    )
    if cond_pass:
        return (
            "warning",
            True,
            strict_steps,
            f"Warning: minor mid-base tick <=5% ({' → '.join(f'{d:.1f}%' for d in depths)})",
        )

    if max_expansion_pct > (cfg.conditional_expansion_tolerance - 1.0) * 100.0:
        detail = f"Non-monotonic expansion: {worst_pair}"
    elif t_last > cfg.strict_final_vs_first_ratio * t1:
        detail = f"Final contraction {t_last:.1f}% > 50% of T1 ({t1:.1f}%)"
    else:
        detail = f"Right-side contraction {t_last:.1f}% > {cfg.strict_final_max_depth_pct:.1f}% max"

    return "fail", False, strict_steps, detail


def _compute_structural_stop(
    base_df: pd.DataFrame,
    dates: list[str],
    contractions: list[dict[str, Any]],
    pivot_price: float,
    atr_14: float,
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Anchor stop 0.5% below T_last low with noise guardrail and 8% hard risk gate."""
    if contractions:
        last_c = contractions[-1]
        anchor_low = float(last_c["trough_low"])
        anchor_time = str(last_c["trough_time"])
        primary_stop = anchor_low * (1.0 - cfg.stop_buffer_pct)
        stop_source = f"0.5% below {last_c['id']} low"
    else:
        tail_10 = base_df.tail(10)
        lows_10 = tail_10["Low"].astype(float)
        min_pos = int(np.argmin(lows_10.to_numpy()))
        anchor_low = float(lows_10.iloc[min_pos])
        idx_val = tail_10.index[min_pos]
        anchor_time = idx_val.strftime("%Y-%m-%d") if hasattr(idx_val, "strftime") else str(idx_val)[:10]
        primary_stop = anchor_low * (1.0 - cfg.stop_buffer_pct)
        stop_source = "0.5% below 10D low"

    stop_loss = primary_stop
    pivot_risk_pct = ((pivot_price - stop_loss) / pivot_price) * 100.0 if pivot_price > 0 else 0.0
    stop_dist = pivot_price - stop_loss

    # Noise / tight-stop guardrail
    too_tight_pct = pivot_risk_pct < cfg.min_pivot_risk_pct
    too_tight_atr = atr_14 > 0 and stop_dist < cfg.min_stop_atr_multiple * atr_14
    if pivot_price > 0 and (too_tight_pct or too_tight_atr):
        min_noise_dist = max(
            pivot_price * (cfg.min_pivot_risk_pct / 100.0),
            cfg.min_stop_atr_multiple * atr_14 if atr_14 > 0 else 0.0,
        )
        max_allowed_stop = pivot_price - min_noise_dist

        candidates: list[tuple[float, Optional[str], Optional[float], str]] = []
        if len(contractions) >= 2:
            prev_c = contractions[-2]
            prev_low = float(prev_c["trough_low"])
            prev_stop = prev_low * (1.0 - cfg.stop_buffer_pct)
            candidates.append(
                (prev_stop, str(prev_c["trough_time"]), prev_low, f"0.5% below {prev_c['id']} low (guardrail)")
            )
        if atr_14 > 0:
            atr_stop = pivot_price - cfg.fallback_stop_atr_multiple * atr_14
            candidates.append(
                (atr_stop, None, None, f"Pivot - {cfg.fallback_stop_atr_multiple:.1f}× ATR(14) (guardrail)")
            )

        valid = [c for c in candidates if 0 < c[0] <= max_allowed_stop + 1e-9]
        if valid:
            # Tightest candidate that respects the minimum noise buffer
            best = max(valid, key=lambda c: c[0])
            stop_loss, anchor_time, anchor_low, stop_source = best
        elif atr_14 > 0:
            stop_loss = max(0.01, pivot_price - cfg.fallback_stop_atr_multiple * atr_14)
            anchor_time = None
            anchor_low = None
            stop_source = f"Pivot - {cfg.fallback_stop_atr_multiple:.1f}× ATR(14) (guardrail)"
        else:
            stop_loss = max(0.01, max_allowed_stop)
            anchor_time = None
            anchor_low = None
            stop_source = f"{cfg.min_pivot_risk_pct:.1f}% min noise buffer (guardrail)"

    stop_loss = round(float(stop_loss), 2)
    risk_pct = round(((pivot_price - stop_loss) / pivot_price) * 100.0, 2) if pivot_price > 0 else 0.0
    risk_passed = 0.0 < risk_pct <= cfg.max_pivot_risk_pct

    return {
        "stop_loss": stop_loss,
        "stop_source": stop_source,
        "stop_anchor_time": anchor_time,
        "stop_anchor_low": None if anchor_low is None else round(float(anchor_low), 2),
        "risk_pct": risk_pct,
        "risk_passed": risk_passed,
    }


def analyze_vcp(
    df: pd.DataFrame,
    sma_50: float,
    tight_spread_threshold_pct: Optional[float] = None,
    vdu_threshold_pct: Optional[float] = None,
    config: Phase2Config = PHASE2_CONFIG,
) -> dict[str, Any]:
    """Analyze active base VCP/Ascending Base, monotonicity, structural risk, 50SMA extension, and VDU."""
    tight_thresh = (
        tight_spread_threshold_pct
        if tight_spread_threshold_pct is not None
        else config.tight_spread_threshold_pct
    )
    vdu_thresh = vdu_threshold_pct if vdu_threshold_pct is not None else config.vdu_threshold_pct

    base_df = df.tail(min(len(df), config.vcp_lookback_bars)).copy()
    dates = _format_bar_dates(base_df.index)
    close = base_df["Close"].astype(float)
    high = base_df["High"].astype(float)
    volume = base_df["Volume"].astype(float)
    current_price = float(close.iloc[-1])

    # 1. Single-base swing extraction & pattern classification
    raw_swings = _extract_raw_swings(
        dates=dates,
        highs=high.to_numpy(),
        lows=base_df["Low"].astype(float).to_numpy(),
        min_retrace_pct=config.swing_min_retrace_pct,
        min_contraction_depth_pct=config.min_contraction_depth_pct,
    )
    merged_swings = _merge_continuing_pullbacks(raw_swings)
    contractions, pattern_type, base_ceiling_price = _isolate_active_base(merged_swings, config)

    base_start_date = contractions[0]["peak_time"] if contractions else (dates[0] if dates else None)
    if base_ceiling_price <= 0:
        base_ceiling_price = round(float(high.max()), 2)

    # 2. Strict progressive volatility contraction + secondary ATR confirmation
    contraction_status, progressive_contraction, contractions_count, contraction_detail = _evaluate_monotonicity(
        contractions, config
    )
    segment_spreads = [round(float(c["depth_pct"]), 2) for c in contractions]

    atr_10_pct = _atr_pct(base_df, config.atr_short_window)
    atr_40_pct = _atr_pct(base_df, min(config.atr_long_window, len(base_df)))
    atr_14 = _atr_value(base_df, config.atr_risk_window)
    atr_compressed = (atr_40_pct > 0) and (atr_10_pct < atr_40_pct)

    w_right_10 = base_df.tail(10)
    w_right_5 = base_df.tail(5)
    spread_10d = _hl_spread_pct(w_right_10)
    spread_5d = _hl_spread_pct(w_right_5)
    tight_right_side = spread_10d < tight_thresh

    # 3. Pivot price: 10D right-side lookback excluding current bar (-1), filtering >3% outlier wicks
    prior_highs = high.iloc[-11:-1]
    if len(prior_highs) >= 2:
        top_two = prior_highs.nlargest(2).values
        if top_two[1] > 0 and (top_two[0] - top_two[1]) / top_two[1] > 0.03:
            pivot_price = float(top_two[1])
        else:
            pivot_price = float(top_two[0])
    elif len(prior_highs) == 1:
        pivot_price = float(prior_highs.max())
    else:
        pivot_price = float(high.iloc[-1])
    pivot_price = round(pivot_price, 2)

    pct_from_pivot = ((current_price - pivot_price) / pivot_price) * 100.0 if pivot_price > 0 else 0.0

    # 4. Structural Stop-Loss & Hard 8% Risk Gate
    stop_info = _compute_structural_stop(
        base_df=base_df,
        dates=dates,
        contractions=contractions,
        pivot_price=pivot_price,
        atr_14=atr_14,
        cfg=config,
    )

    # 5. 50 SMA Extension Filter
    ext_cmp_50sma = ((current_price - sma_50) / sma_50) * 100.0 if sma_50 > 0 else 0.0
    ext_pivot_50sma = ((pivot_price - sma_50) / sma_50) * 100.0 if sma_50 > 0 else 0.0

    if ext_pivot_50sma <= config.ext_50sma_pass_pct:
        ext_50sma_status = "pass"
    elif ext_pivot_50sma <= config.ext_50sma_caution_pct:
        ext_50sma_status = "caution"
    else:
        ext_50sma_status = "fail"

    # 6. Outlier-Resistant VDU using median(Volume, 50) + pocket dry-up days in T_last
    vol_tail = volume.tail(config.vdu_baseline_window) if len(volume) >= 20 else volume
    vol_50d_median = float(vol_tail.median()) if not vol_tail.empty else 0.0
    vol_10d = float(volume.tail(10).mean())
    vol_3d = float(volume.tail(3).mean())

    vol_10d_ratio_pct = (vol_10d / vol_50d_median * 100.0) if vol_50d_median > 0 else 100.0
    vol_3d_ratio_pct = (vol_3d / vol_50d_median * 100.0) if vol_50d_median > 0 else 100.0
    vol_dry_up_pct = min(vol_10d_ratio_pct, vol_3d_ratio_pct)

    if contractions:
        t_last_vols = volume.iloc[contractions[-1]["peak_idx"] :]
    else:
        t_last_vols = volume.tail(10)

    pocket_cutoff = vol_50d_median * (config.vdu_pocket_day_pct / 100.0)
    pocket_dry_days = int((t_last_vols < pocket_cutoff).sum()) if vol_50d_median > 0 else 0
    latest_vol_vs_median = (float(volume.iloc[-1]) / vol_50d_median) if vol_50d_median > 0 else 1.0

    volume_dry_up = (
        ((vol_10d_ratio_pct < vdu_thresh) or (vol_3d_ratio_pct < vdu_thresh))
        and (pocket_dry_days >= config.vdu_min_pocket_days)
    )

    # 7. Deterministic 4-State Status Badge State Machine
    phase2_structure_ok = (
        contraction_status in ("pass", "warning")
        and tight_right_side
        and volume_dry_up
        and stop_info["risk_passed"]
    )
    is_extended_50sma = ext_50sma_status == "fail"
    is_extended_pivot = pct_from_pivot > config.actionable_max_above_pivot_pct

    if is_extended_pivot or (tight_right_side and is_extended_50sma):
        setup_status = "Extended"
        status_label = (
            "Extended — Wait for 50 SMA"
            if is_extended_50sma
            else f"Extended (+{pct_from_pivot:.1f}% above Pivot)"
        )
    elif phase2_structure_ok and not is_extended_50sma:
        breaking_through = 0.0 <= pct_from_pivot <= config.actionable_max_above_pivot_pct
        expanding_near = (
            config.actionable_min_below_pivot_pct <= pct_from_pivot < 0.0
            and latest_vol_vs_median >= config.actionable_expanding_vol_mult
        )
        if breaking_through or expanding_near:
            setup_status = "Actionable"
            status_label = "Actionable"
        elif config.ready_min_below_pivot_pct <= pct_from_pivot < 0.0:
            setup_status = "Ready"
            status_label = "Ready / Near Pivot"
        else:
            setup_status = "Developing"
            status_label = "Developing / Watchlist"
    else:
        setup_status = "Developing"
        status_label = "Developing / Watchlist"

    return {
        "setup_status": setup_status,
        "status_label": status_label,
        "pattern_type": pattern_type,
        "contraction_status": contraction_status,
        "contraction_detail": contraction_detail,
        "base_ceiling_price": base_ceiling_price,
        "base_start_date": base_start_date,
        "contractions": contractions,
        "pivot_price": pivot_price,
        "pct_from_pivot": round(pct_from_pivot, 2),
        "stop_loss": stop_info["stop_loss"],
        "stop_source": stop_info["stop_source"],
        "stop_anchor_time": stop_info["stop_anchor_time"],
        "stop_anchor_low": stop_info["stop_anchor_low"],
        "risk_pct": stop_info["risk_pct"],
        "risk_passed": stop_info["risk_passed"],
        "right_side_spread_10d_pct": round(spread_10d, 2),
        "right_side_spread_5d_pct": round(spread_5d, 2),
        "atr_10_pct": round(atr_10_pct, 2),
        "atr_40_pct": round(atr_40_pct, 2),
        "atr_14": round(atr_14, 2),
        "atr_compressed": atr_compressed,
        "contraction_count": contractions_count,
        "contraction_sequence_pct": segment_spreads,
        "progressive_contraction": progressive_contraction,
        "tight_right_side": tight_right_side,
        "vol_50d_median": round(vol_50d_median, 1),
        "vol_10d_vs_50d_pct": round(vol_10d_ratio_pct, 2),
        "vol_3d_vs_50d_pct": round(vol_3d_ratio_pct, 2),
        "vol_dry_up_pct": round(vol_dry_up_pct, 2),
        "pocket_dry_days": pocket_dry_days,
        "volume_dry_up": volume_dry_up,
        "pct_above_sma50": round(ext_cmp_50sma, 2),
        "ext_cmp_50sma_pct": round(ext_cmp_50sma, 2),
        "ext_pivot_50sma_pct": round(ext_pivot_50sma, 2),
        "ext_50sma_status": ext_50sma_status,
    }


class VcpDetectorLayer(ScreeningLayer):
    """Phase 2 layer evaluating single-base VCP, structural risk, 50 SMA extension, and median VDU."""

    name = "vcp"

    def __init__(
        self,
        tight_spread_threshold_pct: Optional[float] = None,
        vdu_threshold_pct: Optional[float] = None,
        config: Phase2Config = PHASE2_CONFIG,
    ) -> None:
        self.config = config
        self.tight_spread_threshold_pct = (
            tight_spread_threshold_pct
            if tight_spread_threshold_pct is not None
            else config.tight_spread_threshold_pct
        )
        self.vdu_threshold_pct = vdu_threshold_pct if vdu_threshold_pct is not None else config.vdu_threshold_pct

    def evaluate_universe(
        self,
        snapshots: dict[str, StockSnapshot],
        context: ScanContext,
    ) -> dict[str, LayerEvaluation]:
        results: dict[str, LayerEvaluation] = {}

        for symbol, snap in snapshots.items():
            sma_50 = float(snap.metrics.get("sma_50", 0.0))
            vcp = analyze_vcp(
                snap.ohlcv,
                sma_50=sma_50,
                tight_spread_threshold_pct=self.tight_spread_threshold_pct,
                vdu_threshold_pct=self.vdu_threshold_pct,
                config=self.config,
            )
            snap.metrics.update(vcp)

            status = vcp["setup_status"]
            seq_str = " → ".join(f"{x:.1f}%" for x in vcp["contraction_sequence_pct"]) or "None"
            atr_note = f"ATR10 {vcp['atr_10_pct']:.2f}% vs ATR40 {vcp['atr_40_pct']:.2f}%"
            c_status = vcp["contraction_status"]
            c_actual = (
                "Warning (<=5% tick)"
                if c_status == "warning"
                else f"{vcp['pattern_type']} ({vcp['contraction_count']} steps)"
            )

            rules = [
                RuleEvaluation(
                    rule_id="VCP_1",
                    name="Strict Progressive Contraction",
                    passed=vcp["progressive_contraction"],
                    actual=c_actual,
                    target=f"Monotonic, T_last <= {self.config.strict_final_max_depth_pct:.0f}% & <= 50% T1",
                    detail=f"{vcp['contraction_detail']} | {vcp['pattern_type']}: {seq_str} ({atr_note})",
                ),
                RuleEvaluation(
                    rule_id="VCP_2",
                    name=f"Tight Right Side (10D Spread < {self.tight_spread_threshold_pct:.0f}%)",
                    passed=vcp["tight_right_side"],
                    actual=vcp["right_side_spread_10d_pct"],
                    target=f"< {self.tight_spread_threshold_pct:.1f}%",
                    detail=(
                        f"10D H-L spread {vcp['right_side_spread_10d_pct']:.2f}% "
                        f"(5D: {vcp['right_side_spread_5d_pct']:.2f}%)"
                    ),
                ),
                RuleEvaluation(
                    rule_id="VCP_3",
                    name=f"Volume Dry-Up (< {self.vdu_threshold_pct:.0f}% of 50D Median + Pocket Days)",
                    passed=vcp["volume_dry_up"],
                    actual=vcp["vol_dry_up_pct"],
                    target=f"< {self.vdu_threshold_pct:.0f}% & >= {self.config.vdu_min_pocket_days} pocket day",
                    detail=(
                        f"10D/50D med: {vcp['vol_10d_vs_50d_pct']:.1f}% | "
                        f"3D/50D med: {vcp['vol_3d_vs_50d_pct']:.1f}% | "
                        f"Pocket days (<50% med): {vcp['pocket_dry_days']}"
                    ),
                ),
                RuleEvaluation(
                    rule_id="VCP_4",
                    name=f"50 SMA Extension Filter (Pivot <= {self.config.ext_50sma_caution_pct:.0f}%)",
                    passed=vcp["ext_50sma_status"] != "fail",
                    actual=f"{vcp['ext_pivot_50sma_pct']:+.1f}%",
                    target=f"<= {self.config.ext_50sma_pass_pct:.0f}% Pass / <= {self.config.ext_50sma_caution_pct:.0f}% Caution",
                    detail=(
                        f"Pivot {vcp['ext_pivot_50sma_pct']:+.2f}% vs 50 SMA | "
                        f"CMP {vcp['ext_cmp_50sma_pct']:+.2f}% vs 50 SMA ({vcp['ext_50sma_status'].upper()})"
                    ),
                ),
                RuleEvaluation(
                    rule_id="VCP_5",
                    name=f"Structural Stop & Risk <= {self.config.max_pivot_risk_pct:.0f}%",
                    passed=vcp["risk_passed"],
                    actual=f"{vcp['risk_pct']:.2f}%",
                    target=f"<= {self.config.max_pivot_risk_pct:.1f}%",
                    detail=(
                        f"Pivot ₹{vcp['pivot_price']:.2f} ({vcp['pct_from_pivot']:+.2f}%) | "
                        f"Stop ₹{vcp['stop_loss']:.2f} ({vcp['stop_source']}) | "
                        f"Risk {vcp['risk_pct']:.2f}% ({'PASS' if vcp['risk_passed'] else 'TOO WIDE'})"
                    ),
                ),
            ]

            results[symbol] = LayerEvaluation(
                layer_name=self.name,
                passed=status in ("Actionable", "Ready"),
                score=float(vcp["contraction_count"]),
                rules=rules,
                metrics=vcp,
            )

        return results
