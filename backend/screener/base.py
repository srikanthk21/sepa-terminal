"""Abstract interfaces for pluggable multi-phase screening layers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from backend.models import LayerEvaluation, UniverseTicker


@dataclass
class StockSnapshot:
    """In-memory representation of a stock and its computed metrics during a scan."""

    ticker: UniverseTicker
    ohlcv: pd.DataFrame
    metrics: dict[str, Any] = field(default_factory=dict)
    layers: dict[str, LayerEvaluation] = field(default_factory=dict)


@dataclass
class ScanContext:
    """Shared scan configuration and benchmark context passed to every layer."""

    liquidity_filter: bool = True
    min_turnover_cr: float = 10.0
    min_rs_rating: int = 70
    benchmark_df: Optional[pd.DataFrame] = None
    extra: dict[str, Any] = field(default_factory=dict)


class ScreeningLayer(ABC):
    """Base class for all Phase 1+ screening layers (Trend, Fundamentals, VCP, Risk)."""

    name: str = "base"

    @abstractmethod
    def evaluate_universe(
        self,
        snapshots: dict[str, StockSnapshot],
        context: ScanContext,
    ) -> dict[str, LayerEvaluation]:
        """Evaluate all valid snapshots and return a LayerEvaluation per symbol."""
        raise NotImplementedError
