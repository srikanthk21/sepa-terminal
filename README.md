# Indian Market SEPA Stock Screener (Phase 1)

Modular FastAPI + SQLite web application that screens NSE equities (`Nifty 50` fast-test and `Nifty 500`) using Mark Minervini's 8-point SEPA Trend Template rules.

## Project Structure

```text
sepa-terminal/
├── backend/
│   ├── config.py
│   ├── main.py                  # FastAPI endpoints & static SPA serving
│   ├── models.py                # Pydantic schemas
│   ├── data/
│   │   ├── fetcher.py           # Batched yfinance downloader (^NSEI + .NS)
│   │   └── universe.py          # Universe loader (Nifty 50 / Nifty 500)
│   ├── db/
│   │   └── repository.py        # SQLite persistence (extensible layer_results JSON)
│   └── screener/
│       ├── base.py              # Abstract ScreeningLayer interface for Phase 2+
│       ├── indicators.py        # SMAs, 52W High/Low, 20D turnover, weighted RS rating
│       ├── pipeline.py          # Composable screening orchestrator
│       └── rules/
│           ├── liquidity.py     # Optional 20D avg turnover > ₹10 Cr filter
│           └── sepa_trend.py    # 8-point Minervini SEPA Trend Template
├── data/
│   └── universes/
│       ├── nifty50.json
│       └── nifty500.json
├── frontend/
│   └── index.html               # Responsive single-page UI (Tailwind CSS + JS)
├── tests/
│   ├── test_api.py
│   └── test_sepa_rules.py
└── requirements.txt
```

## Run Locally

```bash
cd /home/ubuntu/sepa-terminal
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

## Run Tests

```bash
cd /home/ubuntu/sepa-terminal
pytest -v
```
