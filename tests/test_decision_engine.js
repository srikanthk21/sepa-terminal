const assert = require('assert');
const Engine = require('../frontend/utils/decisionEngine.js');

const baseStock = {
  symbol: 'TESTCO',
  rs_rating: 92,
  sepa_passed: true,
  tight_right_side: true,
  setup_status: 'Actionable',
};

// 1. All 4 gates PASS under Risk-On (1.0% risk) -> BUY FULL + exact share sizing
{
  const dec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 102,
    pivotPrice: 100, // +2.0% -> PASS
    hardStop: 97,    // 4.90% risk -> PASS
    volumeMultiple: 1.8, // >= 1.5x -> PASS
    dcrPct: 80,          // >= 70% -> PASS
    regimeId: 'risk_on',
    accountCapital: 1000000,
  });
  assert.strictEqual(dec.verdict, 'BUY');
  assert.strictEqual(dec.bannerLabel, 'BUY FULL');
  assert.strictEqual(dec.effectiveRiskPct, 1.0);
  // Risk = 10,000; risk/share = 102 - 97 = 5 -> 2000 shares
  assert.strictEqual(dec.sizing.riskAmount, 10000);
  assert.strictEqual(dec.sizing.shares, 2000);
  assert.strictEqual(dec.sizing.capitalDeployed, 204000);
  assert.strictEqual(dec.sizing.concentrationWarning, false);
  assert.strictEqual(dec.sizing.target2R, 112);
  assert.strictEqual(dec.sizing.projectedProfit2R, 20000);
}

// 2. Choppy regime caps valid setup at PILOT 0.5%
{
  const dec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 102,
    pivotPrice: 100,
    hardStop: 97,
    volumeMultiple: 1.8,
    dcrPct: 80,
    regimeId: 'choppy',
    accountCapital: 1000000,
  });
  assert.strictEqual(dec.verdict, 'PILOT');
  assert.strictEqual(dec.bannerLabel, 'PILOT 0.5%');
  assert.strictEqual(dec.effectiveRiskPct, 0.5);
  assert.strictEqual(dec.sizing.shares, 1000);
}

// 3. Risk-Off regime forces 0 shares and WAIT / SKIP
{
  const dec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 102,
    pivotPrice: 100,
    hardStop: 97,
    volumeMultiple: 2.0,
    dcrPct: 90,
    regimeId: 'risk_off',
    accountCapital: 1000000,
  });
  assert.strictEqual(dec.verdict, 'WAIT');
  assert.strictEqual(dec.sizing.shares, 0);
  assert.strictEqual(dec.sizing.riskAmount, 0);

  const skipDec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 106.5, // extended -> gate 1 FAIL -> SKIP even in risk_off
    pivotPrice: 100,
    hardStop: 101,
    volumeMultiple: 2.0,
    dcrPct: 90,
    regimeId: 'risk_off',
    accountCapital: 1000000,
  });
  assert.strictEqual(skipDec.verdict, 'SKIP');
  assert.strictEqual(skipDec.bannerLabel, 'SKIP');
  assert.strictEqual(skipDec.sizing.shares, 0);
}

// 4. Live Price slider transitions: below pivot (-2% -> WAIT), extended (+6.2% -> SKIP)
{
  const waitDec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 98,
    pivotPrice: 100,
    hardStop: 95,
    volumeMultiple: 1.6,
    dcrPct: 75,
    regimeId: 'risk_on',
    accountCapital: 1000000,
  });
  assert.strictEqual(waitDec.gates[0].status, 'WAIT');
  assert.strictEqual(waitDec.verdict, 'WAIT');
  assert.strictEqual(waitDec.sizing.shares, 0);

  const extDec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 106.2,
    pivotPrice: 100,
    hardStop: 101,
    volumeMultiple: 2.0,
    dcrPct: 85,
    regimeId: 'risk_on',
    accountCapital: 1000000,
  });
  assert.strictEqual(extDec.gates[0].status, 'FAIL');
  assert.strictEqual(extDec.verdict, 'SKIP');
  assert.strictEqual(extDec.bannerLabel, 'SKIP');
  assert.strictEqual(extDec.sizing.shares, 0);
}

// 5. Tight stop concentration warning (>25% capital deployed) & INR formatting + Order Ticket
{
  const concDec = Engine.evaluateDecision({
    stock: baseStock,
    livePrice: 1000,
    pivotPrice: 995,
    hardStop: 980, // 2% stop -> 10,000 / 20 = 500 shares -> ₹5,00,000 = 50% of ₹10,00,000!
    volumeMultiple: 1.8,
    dcrPct: 80,
    regimeId: 'risk_on',
    accountCapital: 1000000,
  });
  assert.strictEqual(concDec.sizing.shares, 500);
  assert.strictEqual(concDec.sizing.concentrationWarning, true);
  assert.strictEqual(Engine.formatINR(1000000, 0), '₹10,00,000');
  const ticket = Engine.buildOrderTicketText({
    symbol: 'TESTCO',
    decision: concDec,
    livePrice: 1000,
    hardStop: 980,
  });
  assert(ticket.includes('Ticker: TESTCO.NS'));
  assert(ticket.includes('Quantity: 500 shares'));
  assert(ticket.includes('2R Target: ₹1,040.00'));
}

// 6. Focus List funnel filtering rules
{
  const validCandidate = {
    symbol: 'VALID1',
    industry: 'Capital Goods',
    setup_status: 'Actionable',
    rs_rating: 85,
    pct_from_52w_high: -8.0,
    pivot_price: 100,
    stop_loss: 94, // 6% <= 8%
    pct_from_pivot: -0.5,
    right_side_spread_10d_pct: 4.5,
  };
  assert.strictEqual(Engine.passesFocusFunnel(validCandidate), true);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, setup_status: 'Ready' }), true);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, setup_status: 'Tightening' }), true);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, setup_status: 'Extended' }), false);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, setup_status: 'Developing' }), false);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, setup_status: 'Loose' }), false);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, rs_rating: 79 }), false);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, rs_rating: 80 }), true);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, pct_from_52w_high: -15.1 }), false);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, pct_from_52w_high: -15.0 }), true);
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, stop_loss: 91.5 }), false); // 8.5% > 8%
  assert.strictEqual(Engine.passesFocusFunnel({ ...validCandidate, stop_loss: 92.0 }), true);  // 8.0% <= 8%
}

// 7. Focus List ranking (40% RS + 35% 10D Tightness + 25% Pivot Proximity), max 3 per sector, max 15 total
{
  const candidates = [];
  // 5 Financial Services stocks (high scores -> only top 3 should survive sector cap)
  for (let i = 0; i < 5; i++) {
    candidates.push({
      symbol: `FIN${i}`,
      industry: 'Financial Services',
      setup_status: 'Actionable',
      rs_rating: 95 - i,
      pct_from_52w_high: -3.0,
      pivot_price: 100,
      stop_loss: 95,
      pct_from_pivot: -0.5,
      right_side_spread_10d_pct: 3.0 + i * 0.5,
    });
  }
  // 16 more stocks spread across 6 other sectors (max 3 each -> enough to fill top 15)
  const sectors = ['Capital Goods', 'Healthcare', 'Power', 'Auto', 'IT', 'Chemicals'];
  for (let i = 0; i < 16; i++) {
    candidates.push({
      symbol: `OTH${String(i).padStart(2, '0')}`,
      industry: sectors[i % sectors.length],
      setup_status: i % 2 === 0 ? 'Actionable' : 'Tightening',
      rs_rating: 90 - (i % 10),
      pct_from_52w_high: -5.0,
      pivot_price: 200,
      stop_loss: 190,
      pct_from_pivot: -1.0 - (i % 4),
      right_side_spread_10d_pct: 4.0 + (i % 5),
    });
  }
  // Add an Extended & a low-RS stock that should be filtered out before ranking
  candidates.push({
    symbol: 'EXT99',
    industry: 'Power',
    setup_status: 'Extended',
    rs_rating: 99,
    pct_from_52w_high: -1.0,
    pivot_price: 100,
    stop_loss: 96,
    pct_from_pivot: 8.0,
    right_side_spread_10d_pct: 2.0,
  });

  const focusList = Engine.buildFocusList(candidates);
  assert.strictEqual(focusList.length, 15);
  assert.strictEqual(focusList.some(x => x.symbol === 'EXT99'), false);

  // Verify sector cap <= 3 across all sectors
  const sectorCounts = {};
  for (const item of focusList) {
    sectorCounts[item.industry] = (sectorCounts[item.industry] || 0) + 1;
    assert(sectorCounts[item.industry] <= 3, `Sector ${item.industry} exceeded cap 3`);
  }
  assert.strictEqual(sectorCounts['Financial Services'], 3);
  assert.strictEqual(focusList[0].symbol, 'FIN0');

  // Verify descending focusScore ordering
  for (let i = 1; i < focusList.length; i++) {
    assert(focusList[i - 1].focusScore >= focusList[i].focusScore);
  }
}

// 8. Chart Stage 1 -> Stage 2 detection and VCP T1..T4 contraction legs
{
  const bars = [];
  for (let i = 0; i < 120; i++) {
    const dt = new Date(Date.UTC(2026, 0, 1 + i)).toISOString().slice(0, 10);
    // First 30 bars: Stage 1 basing (close oscillating around 150/200 SMA, 150 <= 200)
    // Next 90 bars: Stage 2 uptrend + progressive VCP tightening
    const isS1 = i < 30;
    const sma200 = 100 + (isS1 ? 0 : (i - 30) * 0.2);
    const sma150 = isS1 ? 99 : 102 + (i - 30) * 0.3;
    const sma50 = isS1 ? 100 : 108 + (i - 30) * 0.4;
    const baseClose = isS1 ? 100 : 112 + (i - 30) * 0.5;
    let halfSpread = 0.02;
    if (i >= 30 && i < 75) halfSpread = 0.10;       // T1 ~18%
    else if (i >= 75 && i < 100) halfSpread = 0.06; // T2 ~11%
    else if (i >= 100 && i < 110) halfSpread = 0.035; // T3 ~6.8%
    else if (i >= 110) halfSpread = 0.015;          // T4 ~3.0%

    bars.push({
      time: dt,
      open: baseClose,
      high: baseClose * (1 + halfSpread),
      low: baseClose * (1 - halfSpread),
      close: baseClose,
      volume: 1000000,
      sma_50: sma50,
      sma_150: sma150,
      sma_200: sma200,
    });
  }

  const analysis = Engine.analyzeChartStagesAndVcp(bars);
  assert.strictEqual(analysis.barStages[0], 'S1');
  assert.strictEqual(analysis.currentStage, 'S2');
  assert.strictEqual(analysis.currentStageDays, 90);
  assert(analysis.stageMarkers.some(m => m.text === 'Stage 1'));
  assert(analysis.stageMarkers.some(m => m.text === 'Stage 2 ↑'));
  assert.strictEqual(analysis.vcpLegs.length, 4);
  for (const leg of analysis.vcpLegs) {
    assert(leg.startIdx < leg.endIdx, `${leg.id} peak must precede trough`);
    assert(leg.high > leg.low, `${leg.id} peak high must exceed trough low`);
  }
  assert(analysis.vcpLegs[0].spreadPct > analysis.vcpLegs[1].spreadPct);
  assert(analysis.vcpLegs[1].spreadPct > analysis.vcpLegs[2].spreadPct);
  assert(analysis.vcpLegs[2].spreadPct > analysis.vcpLegs[3].spreadPct);
}

// 9. Chart peak-to-trough ignores pure monotonic rally (low before high)
{
  const rallyBars = [];
  for (let i = 0; i < 60; i++) {
    const dt = new Date(Date.UTC(2026, 2, 1 + i)).toISOString().slice(0, 10);
    const lo = 100 + i * 3;
    const hi = lo + 1;
    rallyBars.push({
      time: dt,
      open: lo,
      high: hi,
      low: lo,
      close: hi,
      volume: 100000,
      sma_50: 100,
      sma_150: 95,
      sma_200: 90,
    });
  }
  const rallyAnalysis = Engine.analyzeChartStagesAndVcp(rallyBars);
  assert.strictEqual(rallyAnalysis.vcpLegs.length, 0);
}

console.log('All DecisionEngine unit tests passed!');
