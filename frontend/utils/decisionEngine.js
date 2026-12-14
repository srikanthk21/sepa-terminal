/**
 * Phase 3 Decision Cockpit Engine
 * Pure, deterministic 4-gate scoring, regime override, and INR position sizing.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.DecisionEngine = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const REGIMES = {
    risk_on: { id: 'risk_on', label: 'Risk-On (1.0% Risk)', riskPct: 1.0 },
    choppy: { id: 'choppy', label: 'Choppy (0.5% Pilot)', riskPct: 0.5 },
    risk_off: { id: 'risk_off', label: 'Risk-Off (0% Cash)', riskPct: 0.0 },
  };

  function formatINR(value, decimals = 2) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return 'N/A';
    }
    const num = Number(value);
    const absStr = Math.abs(num).toLocaleString('en-IN', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
    return (num < 0 ? '-₹' : '₹') + absStr;
  }

  function formatIndianNumber(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return '';
    }
    return Math.round(Number(value)).toLocaleString('en-IN');
  }

  function parseINRInput(raw) {
    if (raw === null || raw === undefined) return 0;
    const cleaned = String(raw).replace(/[^0-9.]/g, '');
    const parsed = Number(cleaned);
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
  }

  function evaluateGate1Pivot(livePrice, pivotPrice) {
    if (!(livePrice > 0) || !(pivotPrice > 0)) {
      return {
        id: 'gate1',
        title: 'Gate 1 · Pivot & Extension',
        status: 'FAIL',
        metricLabel: 'N/A',
        pctFromPivot: null,
        detail: 'Missing valid Live Price or Pivot Price.',
      };
    }

    const pctFromPivot = ((livePrice - pivotPrice) / pivotPrice) * 100;
    const formatted = `${pctFromPivot >= 0 ? '+' : ''}${pctFromPivot.toFixed(2)}%`;

    if (pctFromPivot > 5.0) {
      return {
        id: 'gate1',
        title: 'Gate 1 · Pivot & Extension',
        status: 'FAIL',
        metricLabel: formatted,
        pctFromPivot,
        detail: `Extended ${formatted} above pivot (> +5.0%) — do not chase.`,
      };
    }

    if (pctFromPivot > 3.0) {
      return {
        id: 'gate1',
        title: 'Gate 1 · Pivot & Extension',
        status: 'CAUTION',
        metricLabel: formatted,
        pctFromPivot,
        detail: `Slightly past +3.0% ideal buy zone (${formatted} above pivot).`,
      };
    }

    if (pctFromPivot >= -0.5) {
      return {
        id: 'gate1',
        title: 'Gate 1 · Pivot & Extension',
        status: 'PASS',
        metricLabel: formatted,
        pctFromPivot,
        detail: `In pivot buy zone (${formatted}, target -0.5% to +3.0%).`,
      };
    }

    return {
      id: 'gate1',
      title: 'Gate 1 · Pivot & Extension',
      status: 'WAIT',
      metricLabel: formatted,
      pctFromPivot,
      detail: `${Math.abs(pctFromPivot).toFixed(2)}% below pivot — wait for breakout trigger.`,
    };
  }

  function evaluateGate2VolumeDcr(volumeMultiple, dcrPct) {
    const vol = Number(volumeMultiple);
    const dcr = Number(dcrPct);
    const metricLabel = `${Number.isFinite(vol) ? vol.toFixed(2) : '0.00'}x · ${Number.isFinite(dcr) ? dcr.toFixed(0) : '0'}% DCR`;

    if (!Number.isFinite(vol) || !Number.isFinite(dcr)) {
      return {
        id: 'gate2',
        title: 'Gate 2 · Volume & Closing Range',
        status: 'FAIL',
        metricLabel,
        detail: 'Invalid volume multiple or closing range.',
      };
    }

    if (vol < 1.0 || dcr < 50.0) {
      const reasons = [];
      if (vol < 1.0) reasons.push(`weak volume ${vol.toFixed(2)}x (< 1.0x)`);
      if (dcr < 50.0) reasons.push(`weak close ${dcr.toFixed(0)}% DCR (< 50%)`);
      return {
        id: 'gate2',
        title: 'Gate 2 · Volume & Closing Range',
        status: 'FAIL',
        metricLabel,
        detail: `Rejected: ${reasons.join(' & ')}.`,
      };
    }

    if (vol >= 1.5 && dcr >= 70.0) {
      return {
        id: 'gate2',
        title: 'Gate 2 · Volume & Closing Range',
        status: 'PASS',
        metricLabel,
        detail: `Institutional pace (${vol.toFixed(2)}x avg) & strong close (${dcr.toFixed(0)}% DCR).`,
      };
    }

    return {
      id: 'gate2',
      title: 'Gate 2 · Volume & Closing Range',
      status: 'CAUTION',
      metricLabel,
      detail: `Moderate demand (${vol.toFixed(2)}x vol, ${dcr.toFixed(0)}% DCR; ideal ≥1.5x & ≥70%).`,
    };
  }

  function evaluateGate3TrendVcp(stock) {
    const sepaPassed = stock.sepa_passed !== false;
    const rsRating = stock.rs_rating !== null && stock.rs_rating !== undefined ? Number(stock.rs_rating) : null;
    const tightRightSide = Boolean(stock.tight_right_side);
    const setupStatus = stock.setup_status || 'Developing';
    const rsLabel = rsRating !== null ? `RS ${rsRating}` : 'RS N/A';

    if (!sepaPassed || (rsRating !== null && rsRating < 70)) {
      const reasons = [];
      if (!sepaPassed) reasons.push('Stage-2 SEPA trend failed');
      if (rsRating !== null && rsRating < 70) reasons.push(`RS ${rsRating} < 70`);
      return {
        id: 'gate3',
        title: 'Gate 3 · Trend & VCP Quality',
        status: 'FAIL',
        metricLabel: `${sepaPassed ? 'SEPA ✓' : 'SEPA ✗'} · ${rsLabel}`,
        detail: reasons.join(' & ') + '.',
      };
    }

    if (setupStatus === 'Extended') {
      return {
        id: 'gate3',
        title: 'Gate 3 · Trend & VCP Quality',
        status: 'FAIL',
        metricLabel: `SEPA ✓ · ${rsLabel} · Extended`,
        detail: 'Extended above 50 SMA — wait for 50 SMA catch-up.',
      };
    }

    if (tightRightSide || setupStatus === 'Actionable' || setupStatus === 'Ready' || setupStatus === 'Tightening') {
      return {
        id: 'gate3',
        title: 'Gate 3 · Trend & VCP Quality',
        status: 'PASS',
        metricLabel: `SEPA ✓ · ${rsLabel} · ${setupStatus === 'Ready' ? 'Ready' : 'Tight'}`,
        detail: `Stage-2 SEPA intact, ${rsLabel}, tight right-side contraction.`,
      };
    }

    return {
      id: 'gate3',
      title: 'Gate 3 · Trend & VCP Quality',
      status: 'CAUTION',
      metricLabel: `SEPA ✓ · ${rsLabel} · ${setupStatus}`,
      detail: `Stage-2 SEPA & ${rsLabel} intact, but setup is ${setupStatus.toLowerCase()} (Phase 2 criteria incomplete).`,
    };
  }

  function evaluateGate4StopGeometry(livePrice, hardStop) {
    if (!(livePrice > 0) || !(hardStop > 0) || hardStop >= livePrice) {
      return {
        id: 'gate4',
        title: 'Gate 4 · Stop Geometry',
        status: 'FAIL',
        metricLabel: 'Invalid Stop',
        stopDistancePct: null,
        detail: 'Hard Stop-Loss must be > ₹0 and strictly below Live Entry Price.',
      };
    }

    const stopDistancePct = ((livePrice - hardStop) / livePrice) * 100;
    const label = `${stopDistancePct.toFixed(2)}% Risk`;

    if (stopDistancePct <= 6.0) {
      return {
        id: 'gate4',
        title: 'Gate 4 · Stop Geometry',
        status: 'PASS',
        metricLabel: label,
        stopDistancePct,
        detail: `Tight ${stopDistancePct.toFixed(2)}% stop distance (≤ 6.0% target).`,
      };
    }

    if (stopDistancePct <= 8.0) {
      return {
        id: 'gate4',
        title: 'Gate 4 · Stop Geometry',
        status: 'CAUTION',
        metricLabel: label,
        stopDistancePct,
        detail: `Moderate ${stopDistancePct.toFixed(2)}% stop distance (6.0%–8.0% caution band).`,
      };
    }

    return {
      id: 'gate4',
      title: 'Gate 4 · Stop Geometry',
      status: 'FAIL',
      metricLabel: label,
      stopDistancePct,
      detail: `Wide ${stopDistancePct.toFixed(2)}% stop (> 8.0%) — poor risk/reward.`,
    };
  }

  function evaluateDecision({ stock, livePrice, pivotPrice, hardStop, volumeMultiple, dcrPct, regimeId, accountCapital }) {
    const regime = REGIMES[regimeId] || REGIMES.risk_on;
    const capital = Math.max(0, Number(accountCapital) || 0);

    const gate1 = evaluateGate1Pivot(livePrice, pivotPrice);
    const gate2 = evaluateGate2VolumeDcr(volumeMultiple, dcrPct);
    const gate3 = evaluateGate3TrendVcp(stock || {});
    const gate4 = evaluateGate4StopGeometry(livePrice, hardStop);

    const gates = [gate1, gate2, gate3, gate4];
    const failGates = gates.filter((g) => g.status === 'FAIL');
    const cautionGates = gates.filter((g) => g.status === 'CAUTION');

    let verdict = 'SKIP';
    let bannerLabel = 'SKIP';
    let effectiveRiskPct = 0.0;
    let reason = '';

    if (regime.id === 'risk_off') {
      verdict = failGates.length > 0 ? 'SKIP' : 'WAIT';
      bannerLabel = verdict === 'SKIP' ? 'SKIP' : 'WAIT';
      effectiveRiskPct = 0.0;
      reason = 'Market Regime is Risk-Off (0% Cash) — no new entries; stay in cash.';
    } else if (failGates.length > 0) {
      verdict = 'SKIP';
      bannerLabel = 'SKIP';
      effectiveRiskPct = 0.0;
      reason = failGates[0].detail;
    } else if (gate1.status === 'WAIT') {
      verdict = 'WAIT';
      bannerLabel = 'WAIT';
      effectiveRiskPct = 0.0;
      reason = gate1.detail;
    } else if (regime.id === 'choppy') {
      verdict = 'PILOT';
      bannerLabel = 'PILOT 0.5%';
      effectiveRiskPct = 0.5;
      reason = cautionGates.length > 0
        ? `Choppy regime + caution on ${cautionGates[0].title.split('·')[1].trim()} — capped at PILOT 0.5%.`
        : `Choppy regime caps valid breakout at PILOT 0.5% sizing (${Number(volumeMultiple).toFixed(1)}x vol).`;
    } else if (cautionGates.length > 0) {
      verdict = 'PILOT';
      bannerLabel = 'PILOT 0.5%';
      effectiveRiskPct = 0.5;
      reason = `${cautionGates[0].detail} Size down to PILOT 0.5%.`;
    } else {
      verdict = 'BUY';
      bannerLabel = 'BUY FULL';
      effectiveRiskPct = regime.riskPct;
      reason = `All 4 gates passed; clean breakout on ${Number(volumeMultiple).toFixed(1)}x volume & ${Number(dcrPct).toFixed(0)}% DCR.`;
    }

    const canSize = verdict === 'BUY' || verdict === 'PILOT';
    const riskAmount = canSize ? capital * (effectiveRiskPct / 100) : 0;
    const riskPerShare = livePrice > 0 && hardStop > 0 && livePrice > hardStop ? livePrice - hardStop : 0;
    const shares = canSize && riskAmount > 0 && riskPerShare > 0 ? Math.floor(riskAmount / riskPerShare) : 0;
    const capitalDeployed = shares * (livePrice > 0 ? livePrice : 0);
    const pctOfAccount = capital > 0 ? (capitalDeployed / capital) * 100 : 0;
    const concentrationWarning = pctOfAccount > 25.0;
    const target2R = riskPerShare > 0 ? livePrice + 2 * riskPerShare : null;
    const projectedProfit2R = shares > 0 && riskPerShare > 0 ? shares * 2 * riskPerShare : 0;

    return {
      verdict,
      bannerLabel,
      reason,
      regime,
      effectiveRiskPct,
      gates,
      sizing: {
        capital,
        riskAmount,
        riskPerShare,
        shares,
        capitalDeployed,
        pctOfAccount,
        concentrationWarning,
        target2R,
        projectedProfit2R,
      },
    };
  }

  const FOCUS_LIST_DEFAULTS = {
    minRsRating: 80,
    maxFrom52wHighPct: 15,
    maxPivotStopPct: 8,
    maxResults: 15,
    maxPerSector: 3,
  };

  function clamp(val, min, max) {
    return Math.min(Math.max(val, min), max);
  }

  function getPctFrom52wHigh(item) {
    if (!item) return null;
    if (item.pct_from_52w_high !== null && item.pct_from_52w_high !== undefined) {
      const val = Number(item.pct_from_52w_high);
      if (Number.isFinite(val)) return val;
    }
    const price = Number(item.current_price ?? item.baselinePrice);
    const high52w = Number(item.high_52w);
    if (Number.isFinite(price) && price > 0 && Number.isFinite(high52w) && high52w > 0) {
      return ((price - high52w) / high52w) * 100;
    }
    return null;
  }

  function getPivotStopDistancePct(item) {
    if (!item) return null;
    const pivot = Number(item.pivot_price);
    const stop = Number(item.stop_loss);
    if (Number.isFinite(pivot) && pivot > 0 && Number.isFinite(stop) && stop > 0) {
      return ((pivot - stop) / pivot) * 100;
    }
    if (item.risk_pct !== null && item.risk_pct !== undefined) {
      const risk = Number(item.risk_pct);
      if (Number.isFinite(risk)) return risk;
    }
    return null;
  }

  function passesFocusFunnel(item, options = {}) {
    if (!item) return false;
    const minRs = options.minRsRating ?? FOCUS_LIST_DEFAULTS.minRsRating;
    const max52wDrop = options.maxFrom52wHighPct ?? FOCUS_LIST_DEFAULTS.maxFrom52wHighPct;
    const maxStopPct = options.maxPivotStopPct ?? FOCUS_LIST_DEFAULTS.maxPivotStopPct;

    // 1. Setup Status: Actionable or Ready (plus legacy Tightening) only
    if (item.setup_status !== 'Actionable' && item.setup_status !== 'Ready' && item.setup_status !== 'Tightening') {
      return false;
    }

    // 2. RS Leadership: RS >= 80
    const rs = Number(item.rs_rating);
    if (!Number.isFinite(rs) || rs < minRs) {
      return false;
    }

    // 3. 52-Week High Proximity: within 15% of 52W high (pct_from_52w_high >= -15)
    const pctFromHigh = getPctFrom52wHigh(item);
    if (pctFromHigh === null || pctFromHigh < -max52wDrop) {
      return false;
    }

    // 4. Stop Geometry: Pivot to Suggested Stop <= 8%
    const stopDistPct = getPivotStopDistancePct(item);
    if (stopDistPct === null || stopDistPct < 0 || stopDistPct > maxStopPct) {
      return false;
    }

    return true;
  }

  function computeFocusScore(item) {
    if (!item) return 0;

    // RS Rating (40%): 0-100 scale
    const rs = Number(item.rs_rating);
    const rsScore = Number.isFinite(rs) ? clamp(rs, 0, 100) : 0;

    // VCP Tightness / Low 10-day Range (35%): tighter 10D spread -> higher score (0% = 100, >=15% = 0)
    const rawSpread10d = item.right_side_spread_10d_pct ?? item.layers?.vcp?.metrics?.right_side_spread_10d_pct;
    let tightnessScore;
    if (rawSpread10d !== null && rawSpread10d !== undefined && Number.isFinite(Number(rawSpread10d))) {
      const spread = Math.max(0, Number(rawSpread10d));
      tightnessScore = clamp(100 * (1 - spread / 15), 0, 100);
    } else {
      tightnessScore = item.tight_right_side ? 75 : 25;
    }

    // Proximity to Pivot (25%): closer to pivot -> higher score (0% away = 100, >=15% away = 0)
    let pctFromPivot = null;
    if (item.pct_from_pivot !== null && item.pct_from_pivot !== undefined && Number.isFinite(Number(item.pct_from_pivot))) {
      pctFromPivot = Number(item.pct_from_pivot);
    } else {
      const price = Number(item.current_price ?? item.baselinePrice);
      const pivot = Number(item.pivot_price);
      if (Number.isFinite(price) && price > 0 && Number.isFinite(pivot) && pivot > 0) {
        pctFromPivot = ((price - pivot) / pivot) * 100;
      }
    }
    const pivotScore = pctFromPivot !== null
      ? clamp(100 * (1 - Math.abs(pctFromPivot) / 15), 0, 100)
      : 0;

    const total = 0.40 * rsScore + 0.35 * tightnessScore + 0.25 * pivotScore;
    return Number(total.toFixed(2));
  }

  function buildFocusList(items, options = {}) {
    if (!Array.isArray(items) || items.length === 0) return [];
    const maxResults = options.maxResults ?? FOCUS_LIST_DEFAULTS.maxResults;
    const maxPerSector = options.maxPerSector ?? FOCUS_LIST_DEFAULTS.maxPerSector;

    const scored = items
      .filter((item) => passesFocusFunnel(item, options))
      .map((item) => ({
        ...item,
        focusScore: computeFocusScore(item),
      }))
      .sort((a, b) => {
        if (b.focusScore !== a.focusScore) return b.focusScore - a.focusScore;
        const rsDiff = (Number(b.rs_rating) || 0) - (Number(a.rs_rating) || 0);
        if (rsDiff !== 0) return rsDiff;
        return String(a.symbol || '').localeCompare(String(b.symbol || ''));
      });

    const sectorCounts = Object.create(null);
    const focusList = [];

    for (const item of scored) {
      const sector = String(item.industry || item.sector || 'NSE').trim() || 'NSE';
      const count = sectorCounts[sector] || 0;
      if (count >= maxPerSector) continue;

      sectorCounts[sector] = count + 1;
      focusList.push(item);
      if (focusList.length >= maxResults) break;
    }

    return focusList;
  }

  function analyzeChartStagesAndVcp(bars, serverOverlay = null) {
    if (!Array.isArray(bars) || bars.length === 0) {
      return {
        barStages: [],
        stageMarkers: [],
        vcpLegs: [],
        currentStage: 'NA',
        currentStageDays: 0,
        patternType: null,
        baseCeilingPrice: null,
        baseStartDate: null,
        stopAnchorTime: null,
        stopAnchorLow: null,
        stopSource: null,
      };
    }

    const n = bars.length;
    const barStages = new Array(n);

    for (let i = 0; i < n; i++) {
      const b = bars[i];
      const s50 = b.sma_50;
      const s150 = b.sma_150;
      const s200 = b.sma_200;
      const s200Prev = i >= 21 ? bars[i - 21].sma_200 : null;

      if (s50 !== null && s50 !== undefined && s150 !== null && s150 !== undefined && s200 !== null && s200 !== undefined) {
        const rising = s200Prev === null || s200Prev === undefined || s200 >= s200Prev;
        if (b.close > s150 && b.close > s200 && s150 > s200 && rising) {
          barStages[i] = 'S2';
        } else if (b.close < s200 && s150 < s200 && s200Prev !== null && s200Prev !== undefined && s200 < s200Prev * 0.995) {
          barStages[i] = 'S4';
        } else {
          barStages[i] = 'S1';
        }
      } else {
        barStages[i] = 'NA';
      }
    }

    // Group into consecutive runs and emit clean transition markers (filtering <4 bar blips)
    const rawRuns = [];
    for (let i = 0; i < n; i++) {
      const st = barStages[i];
      if (!rawRuns.length || rawRuns[rawRuns.length - 1].stage !== st) {
        rawRuns.push({ stage: st, startIdx: i, endIdx: i, length: 1 });
      } else {
        rawRuns[rawRuns.length - 1].endIdx = i;
        rawRuns[rawRuns.length - 1].length += 1;
      }
    }

    const stageMarkers = [];
    let lastMarkedStage = null;
    for (const run of rawRuns) {
      if (run.stage === 'NA' || run.length < 4) continue;
      if (run.stage === lastMarkedStage) continue;

      const time = bars[run.startIdx].time;
      if (run.stage === 'S2') {
        stageMarkers.push({
          time,
          position: 'belowBar',
          color: '#10b981',
          shape: 'arrowUp',
          text: lastMarkedStage === 'S1' ? 'Stage 2 ↑' : 'Stage 2',
        });
      } else if (run.stage === 'S1') {
        stageMarkers.push({
          time,
          position: 'belowBar',
          color: '#f59e0b',
          shape: 'circle',
          text: 'Stage 1',
        });
      } else if (run.stage === 'S4') {
        stageMarkers.push({
          time,
          position: 'aboveBar',
          color: '#f43f5e',
          shape: 'arrowDown',
          text: 'Stage 4',
        });
      }
      lastMarkedStage = run.stage;
    }

    // Current stage & trailing streak
    let currentStage = 'NA';
    let currentStageDays = 0;
    for (let i = n - 1; i >= 0; i--) {
      if (barStages[i] === 'NA') break;
      if (currentStage === 'NA') currentStage = barStages[i];
      if (barStages[i] === currentStage) currentStageDays += 1;
      else break;
    }

    const legPalette = ['#f59e0b', '#38bdf8', '#a78bfa', '#10b981', '#ec4899'];
    let vcpLegs = [];

    if (serverOverlay && Array.isArray(serverOverlay.contractions) && serverOverlay.contractions.length > 0) {
      vcpLegs = serverOverlay.contractions.map((c, idx) => {
        const color = legPalette[idx % legPalette.length];
        return {
          id: c.id || `T${idx + 1}`,
          label: `${c.id || `T${idx + 1}`}`,
          color,
          startIdx: c.peak_idx,
          endIdx: c.trough_idx,
          startTime: c.peak_time,
          endTime: c.trough_time,
          highTime: c.peak_time,
          lowTime: c.trough_time,
          high: Number(c.peak_price),
          low: Number(c.trough_low),
          spreadPct: Number(Number(c.depth_pct).toFixed(1)),
        };
      });
    } else {
      // Fallback chronological peak-to-trough contraction legs when called on raw bars alone
      const legDefs = [
        { id: 'T1', label: 'T1 Base', start: Math.max(0, n - 90), end: Math.max(0, n - 45), color: '#f59e0b' },
        { id: 'T2', label: 'T2 Mid', start: Math.max(0, n - 45), end: Math.max(0, n - 20), color: '#38bdf8' },
        { id: 'T3', label: 'T3 Right', start: Math.max(0, n - 20), end: Math.max(0, n - 10), color: '#a78bfa' },
        { id: 'T4', label: 'T4 Tight', start: Math.max(0, n - 10), end: n, color: '#10b981' },
      ];

      for (const def of legDefs) {
        if (def.end - def.start < 2) continue;
        let bestDepth = 0;
        let bestPeakIdx = -1;
        let bestTroughIdx = -1;
        let bestPeakHigh = 0;
        let bestTroughLow = 0;

        for (let i = def.start; i < def.end - 1; i++) {
          const peakHigh = Number(bars[i].high);
          if (!Number.isFinite(peakHigh) || peakHigh <= 0) continue;

          let troughLow = Infinity;
          let troughIdx = -1;
          for (let j = i + 1; j < def.end; j++) {
            const hj = Number(bars[j].high);
            const lj = Number(bars[j].low);
            if (Number.isFinite(hj) && hj > peakHigh * 1.015) {
              break;
            }
            if (Number.isFinite(lj) && lj < troughLow) {
              troughLow = lj;
              troughIdx = j;
            }
          }

          if (troughIdx > i && Number.isFinite(troughLow) && troughLow < peakHigh) {
            const depth = ((peakHigh - troughLow) / peakHigh) * 100;
            if (depth > bestDepth) {
              bestDepth = depth;
              bestPeakIdx = i;
              bestTroughIdx = troughIdx;
              bestPeakHigh = peakHigh;
              bestTroughLow = troughLow;
            }
          }
        }

        if (bestDepth <= 0 || bestPeakIdx < 0 || bestTroughIdx <= bestPeakIdx) continue;
        vcpLegs.push({
          id: def.id,
          label: def.label,
          color: def.color,
          startIdx: bestPeakIdx,
          endIdx: bestTroughIdx,
          startTime: bars[bestPeakIdx].time,
          endTime: bars[bestTroughIdx].time,
          highTime: bars[bestPeakIdx].time,
          lowTime: bars[bestTroughIdx].time,
          high: bestPeakHigh,
          low: bestTroughLow,
          spreadPct: Number(bestDepth.toFixed(1)),
        });
      }
    }

    return {
      barStages,
      stageMarkers,
      vcpLegs,
      currentStage,
      currentStageDays,
      patternType: serverOverlay?.pattern_type || null,
      baseCeilingPrice: serverOverlay?.base_ceiling_price ?? null,
      baseStartDate: serverOverlay?.base_start_date || null,
      stopAnchorTime: serverOverlay?.stop_anchor_time || null,
      stopAnchorLow: serverOverlay?.stop_anchor_low ?? null,
      stopSource: serverOverlay?.stop_source || null,
    };
  }

  function buildOrderTicketText({ symbol, decision, livePrice, hardStop }) {
    const s = decision.sizing;
    return [
      `=== SEPA EXECUTION TICKET ===`,
      `Ticker: ${symbol}.NS`,
      `Action: ${decision.bannerLabel} (${decision.regime.label})`,
      `Quantity: ${s.shares} shares`,
      `Entry Price: ${formatINR(livePrice)}`,
      `Hard Stop-Loss: ${formatINR(hardStop)}`,
      `Risk Amount: ${formatINR(s.riskAmount)} (${decision.effectiveRiskPct.toFixed(1)}% of ${formatINR(s.capital, 0)})`,
      `Capital Deployed: ${formatINR(s.capitalDeployed)} (${s.pctOfAccount.toFixed(1)}% of account)`,
      `2R Target: ${s.target2R ? formatINR(s.target2R) : 'N/A'} (+${formatINR(s.projectedProfit2R)} est. profit)`,
      `Rationale: ${decision.reason}`,
    ].join('\n');
  }

  return {
    REGIMES,
    FOCUS_LIST_DEFAULTS,
    formatINR,
    formatIndianNumber,
    parseINRInput,
    evaluateGate1Pivot,
    evaluateGate2VolumeDcr,
    evaluateGate3TrendVcp,
    evaluateGate4StopGeometry,
    evaluateDecision,
    getPctFrom52wHigh,
    getPivotStopDistancePct,
    passesFocusFunnel,
    computeFocusScore,
    buildFocusList,
    analyzeChartStagesAndVcp,
    buildOrderTicketText,
  };
});
