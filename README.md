# Autonomous Equity Research Agent

A full-stack AI application that turns a single stock ticker into an equity research report in under two minutes. It pulls financial statements, reads the company's SEC 10-K filing, builds a three-statement financial model, runs a DCF valuation with bear/base/bull scenarios, performs comparable-company analysis, and writes a downloadable PDF report.

**Live demo:** [aiandllm.vercel.app](https://aiandllm.vercel.app/)

Built as the final project for **AI & LLM in Data Science** at Rutgers University (Spring 2026) by **Mithil Kadam, Raghav Bajaj and Raunak**. This repository is the starting point for Mithil's M.S. Statistics – Data Science capstone. The original team repository is [RRB230899/AI-LLM](https://github.com/RRB230899/AI-LLM), and its full commit history is preserved here.

## How it works

The agent runs a fixed 9-step pipeline. All numerical work is deterministic Python; the LLM (Gemini) is limited to choosing peer companies, reading the 10-K MD&A for forward-looking signals, and writing the report narrative.

| Step | Name | What it does |
|---|---|---|
| 1 | `FETCH_FINANCIALS` | Income statement, balance sheet and cash flow (FMP, yfinance fallback); derived ratios |
| 2 | `FETCH_10K` | 10-K from SEC EDGAR; extracts the MD&A section (Item 7) |
| 3 | `FETCH_MACRO` | Fed Funds rate, 10-year Treasury, CPI, GDP growth, unemployment (FRED) |
| 4 | `IDENTIFY_PEERS` | Gemini suggests comparable companies |
| 5 | `FETCH_COMPS` | EV/EBITDA, EV/Revenue and P/E multiples for each peer |
| 6 | `BUILD_PROJECTIONS` | 5-year three-statement model with two-stage revenue growth |
| 7 | `RUN_DCF` | Free cash flow, Gordon Growth terminal value, blended WACC (CAPM) |
| 8 | `COMPUTE_COMPS_VALUATION` | Comps-implied share prices from median peer multiples |
| 9 | `GENERATE_REPORT` | LLM analyst layer adjusts assumptions, then writes the report and PDF |

**LLM analyst layer.** Gemini summarizes the MD&A (and the latest earnings call transcript) into forward signals, then proposes values for five assumptions (near-term and terminal revenue growth; gross, operating and net margin) with a confidence level. Only proposals at or above `MIN_OVERRIDE_CONFIDENCE` are applied, and every value is clipped to fixed bounds.

## Project structure

```
agent/      orchestrator (pipeline), Gemini client, assumption analyst, reflector
models/     three-statement model, DCF, comparable companies
tools/      data sources: yfinance/FMP, SEC EDGAR, FRED
report/     report text generation and PDF rendering (ReportLab)
cache/      cached results for demo tickers
backtest/   historical backtest of the LLM analyst layer (capstone)
tests/      tests for the backtest (no API keys needed)
server.py   FastAPI backend with streaming progress (SSE) and PDF endpoint
docs/       technical report, setup guide, presentation and pitch deck
```

The React frontend is deployed separately on Vercel at [aiandllm.vercel.app](https://aiandllm.vercel.app/) and its source is not part of this repository. The backend runs on Render's free tier, so the first request after a period of inactivity can take up to a minute while the server wakes up.

## Running locally

Requires Python 3.12.

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key
FRED_API_KEY=your_key
FMP_API_KEY=your_key
SEC_EDGAR_USER_AGENT=YourName your-email@example.com
```

Start the server:

```bash
uvicorn server:app --reload
```

Then call `POST /api/analyze` with `{"ticker": "AAPL"}`, or stream progress from `GET /api/analyze/stream/AAPL`. See `docs/report/setup_guide.pdf` for full setup details.

## Results from the course project

| Ticker | Bear | Base | Bull | Market price | LLM overrides |
|---|---|---|---|---|---|
| AAPL | $84.72 | $116.40 | $178.65 | $276.83 | 2/5 |
| NVDA | $56.78 | $69.03 | $86.37 | $199.57 | 1/5 |

A standard DCF does not apply to banks, so JPM results are excluded here (see the technical report, section 7.4).

## Known limitations

- Only a handful of tickers were tested, and the outputs were not evaluated against realized outcomes.
- Bear/bull scenarios use fixed adjustments instead of a probability distribution.
- DCF is not suitable for financial institutions.

## Capstone: backtesting the LLM layer

The `backtest/` folder tests whether Gemini's assumption overrides make forecasts more accurate, using point-in-time SEC data for 41 companies (fiscal years 2019-2022) scored against what actually happened over the next three years. See [backtest/README.md](backtest/README.md) for the design and how to run it.

## Monte Carlo DCF

Besides the bear/base/bull cases, the DCF step reports a fair-value distribution from 10,000 simulations: median, 50% and 80% intervals, and the probability that fair value exceeds the market price. Revenue and net-margin uncertainty come from the model's measured past forecast errors (see [backtest/README.md](backtest/README.md#monte-carlo-dcf-calibration)); without a calibration file the app skips this and reports bear/base/bull only.

## Capstone direction

The capstone extends this project with statistical evaluation: backtesting the pipeline at historical dates, measuring whether the LLM analyst layer improves forecast accuracy over the ratio-only baseline, checking whether Gemini's confidence labels are calibrated, and replacing fixed scenarios with Monte Carlo valuation ranges.

## Documents

- [Technical report](docs/report/technical_report.pdf)
- [Setup guide](docs/report/setup_guide.pdf)
- [Final presentation](docs/presentation/final_presentation.pptx)
- [Pitch deck](docs/presentation/pitch_deck.pptx)
