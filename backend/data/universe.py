"""Configurable NSE stock universe loader."""

import json
from pathlib import Path

from backend.config import UNIVERSE_DIR
from backend.models import UniverseId, UniverseMeta, UniverseTicker

UNIVERSE_CONFIG: dict[UniverseId, dict] = {
    UniverseId.NIFTY50: {
        "file": "nifty50.json",
        "label": "Nifty 50 (Fast Test)",
        "description": "Top 50 large-cap NSE constituents for fast testing and validation.",
    },
    UniverseId.NIFTY500: {
        "file": "nifty500.json",
        "label": "Nifty 500",
        "description": "Broad 500-stock NSE universe across large, mid, and small caps.",
    },
}


def load_universe(universe_id: UniverseId, universe_dir: Path = UNIVERSE_DIR) -> list[UniverseTicker]:
    """Load and validate tickers for the requested universe."""
    meta = UNIVERSE_CONFIG.get(universe_id)
    if meta is None:
        raise ValueError(f"Unsupported universe: {universe_id}")

    file_path = universe_dir / meta["file"]
    if not file_path.exists():
        raise FileNotFoundError(f"Universe file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as fh:
        raw_items = json.load(fh)

    return [UniverseTicker(**item) for item in raw_items]


def list_universes(universe_dir: Path = UNIVERSE_DIR) -> list[UniverseMeta]:
    """Return metadata for all configured universes."""
    result: list[UniverseMeta] = []
    for uid, meta in UNIVERSE_CONFIG.items():
        tickers = load_universe(uid, universe_dir=universe_dir)
        result.append(
            UniverseMeta(
                id=uid,
                label=meta["label"],
                count=len(tickers),
                description=meta["description"],
            )
        )
    return result


def get_universe_label(universe_id: UniverseId) -> str:
    return UNIVERSE_CONFIG[universe_id]["label"]
