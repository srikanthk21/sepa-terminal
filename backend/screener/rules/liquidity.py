"""Optional liquidity filter layer (20-day average turnover > ₹10 Crore)."""

from __future__ import annotations

from backend.models import LayerEvaluation, RuleEvaluation
from backend.screener.base import ScanContext, ScreeningLayer, StockSnapshot


class LiquidityLayer(ScreeningLayer):
    """Filters out illiquid stocks based on 20-day average daily rupee turnover."""

    name = "liquidity"

    def evaluate_universe(
        self,
        snapshots: dict[str, StockSnapshot],
        context: ScanContext,
    ) -> dict[str, LayerEvaluation]:
        results: dict[str, LayerEvaluation] = {}
        threshold = context.min_turnover_cr

        for symbol, snap in snapshots.items():
            turnover = float(snap.metrics.get("avg_turnover_20d_cr", 0.0))
            passed = True if not context.liquidity_filter else (turnover > threshold)

            rule = RuleEvaluation(
                rule_id="LIQ_1",
                name="20D Avg Daily Turnover",
                passed=passed,
                actual=turnover,
                target=f"> ₹{threshold:.1f} Cr" if context.liquidity_filter else "Disabled",
                detail=(
                    f"₹{turnover:.2f} Cr avg daily turnover"
                    + ("" if context.liquidity_filter else " (filter disabled)")
                ),
            )

            results[symbol] = LayerEvaluation(
                layer_name=self.name,
                passed=passed,
                score=turnover,
                rules=[rule],
                metrics={"avg_turnover_20d_cr": turnover, "enabled": context.liquidity_filter},
            )
        return results
