"""Mark Minervini's 8-Point SEPA Trend Template screening layer."""

from __future__ import annotations

from backend.models import LayerEvaluation, RuleEvaluation
from backend.screener.base import ScanContext, ScreeningLayer, StockSnapshot
from backend.screener.indicators import assign_rs_percentile_ratings


class SepaTrendLayer(ScreeningLayer):
    """Evaluates all 8 rules of Minervini's SEPA Trend Template."""

    name = "sepa_trend"

    def evaluate_universe(
        self,
        snapshots: dict[str, StockSnapshot],
        context: ScanContext,
    ) -> dict[str, LayerEvaluation]:
        # Cross-sectional step: compute 1-99 RS percentile ratings across valid universe stocks
        raw_scores = {sym: snap.metrics.get("rs_raw_score") for sym, snap in snapshots.items()}
        rs_ratings = assign_rs_percentile_ratings(raw_scores)

        results: dict[str, LayerEvaluation] = {}
        for symbol, snap in snapshots.items():
            m = snap.metrics
            rs_rating = rs_ratings[symbol]
            m["rs_rating"] = rs_rating

            price = float(m["current_price"])
            sma_50 = float(m["sma_50"])
            sma_150 = float(m["sma_150"])
            sma_200 = float(m["sma_200"])
            sma_200_prev = float(m["sma_200_21d_ago"])
            low_52w = float(m["low_52w"])
            high_52w = float(m["high_52w"])
            pct_above_low = float(m["pct_above_52w_low"])
            pct_from_high = float(m["pct_from_52w_high"])

            rules = [
                RuleEvaluation(
                    rule_id="SEPA_1",
                    name="Price > 150 SMA & 200 SMA",
                    passed=(price > sma_150) and (price > sma_200),
                    actual=price,
                    target=f"> max({sma_150:.2f}, {sma_200:.2f})",
                    detail=f"Close ₹{price:.2f} vs 150D ₹{sma_150:.2f}, 200D ₹{sma_200:.2f}",
                ),
                RuleEvaluation(
                    rule_id="SEPA_2",
                    name="150 SMA > 200 SMA",
                    passed=sma_150 > sma_200,
                    actual=sma_150,
                    target=f"> {sma_200:.2f}",
                    detail=f"150D ₹{sma_150:.2f} vs 200D ₹{sma_200:.2f}",
                ),
                RuleEvaluation(
                    rule_id="SEPA_3",
                    name="200 SMA trending up >= 1 month (21D)",
                    passed=sma_200 > sma_200_prev,
                    actual=sma_200,
                    target=f"> {sma_200_prev:.2f} (21D ago)",
                    detail=f"200D ₹{sma_200:.2f} vs 21D ago ₹{sma_200_prev:.2f}",
                ),
                RuleEvaluation(
                    rule_id="SEPA_4",
                    name="50 SMA > 150 SMA & 200 SMA",
                    passed=(sma_50 > sma_150) and (sma_50 > sma_200),
                    actual=sma_50,
                    target=f"> max({sma_150:.2f}, {sma_200:.2f})",
                    detail=f"50D ₹{sma_50:.2f} vs 150D ₹{sma_150:.2f}, 200D ₹{sma_200:.2f}",
                ),
                RuleEvaluation(
                    rule_id="SEPA_5",
                    name="Price > 50 SMA",
                    passed=price > sma_50,
                    actual=price,
                    target=f"> {sma_50:.2f}",
                    detail=f"Close ₹{price:.2f} vs 50D ₹{sma_50:.2f}",
                ),
                RuleEvaluation(
                    rule_id="SEPA_6",
                    name="Price >= 30% above 52W Low",
                    passed=price >= (1.30 * low_52w),
                    actual=pct_above_low,
                    target=">= +30.0%",
                    detail=f"+{pct_above_low:.2f}% above 52W Low (₹{low_52w:.2f})",
                ),
                RuleEvaluation(
                    rule_id="SEPA_7",
                    name="Price within 25% of 52W High",
                    passed=price >= (0.75 * high_52w),
                    actual=pct_from_high,
                    target=">= -25.0%",
                    detail=f"{pct_from_high:.2f}% from 52W High (₹{high_52w:.2f})",
                ),
                RuleEvaluation(
                    rule_id="SEPA_8",
                    name=f"RS Rating >= {context.min_rs_rating}",
                    passed=rs_rating >= context.min_rs_rating,
                    actual=rs_rating,
                    target=f">= {context.min_rs_rating}",
                    detail=f"RS Rating {rs_rating}/99 (raw weighted score {m.get('rs_raw_score')})",
                ),
            ]

            passed_count = sum(1 for r in rules if r.passed)
            passed_all = passed_count == len(rules)

            results[symbol] = LayerEvaluation(
                layer_name=self.name,
                passed=passed_all,
                score=float(rs_rating),
                rules=rules,
                metrics={
                    "rules_passed": passed_count,
                    "rules_total": len(rules),
                    "rs_rating": rs_rating,
                },
            )

        return results
