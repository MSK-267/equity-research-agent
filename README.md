# Autonomous Equity Research Agent

A full-stack AI application that turns a stock ticker into an equity research report in a few minutes. It pulls financial statements, reads the company's SEC 10-K filing, builds a three-statement financial model, runs a DCF valuation, performs comparable-company analysis, and writes a downloadable PDF report.

**Live app:** [equity-research-agent-three.vercel.app](https://equity-research-agent-three.vercel.app)
(frontend on Vercel, backend on Render's free tier: the first request after a period of inactivity can take about a minute while the server starts)

This repository extends the final project for **AI & LLM in Data Science** at Rutgers University (Spring 2026), built by **Mithil Kadam, Raghav Bajaj and Raunak** ([original repository](https://github.com/RRB230899/AI-LLM), [original demo](https://aiandllm.vercel.app/)). The extensions are Mithil Kadam's M.S. Statistics – Data Science capstone: a statistical backtest of the LLM layer, a Monte Carlo DCF calibrated on measured forecast errors, and fixes to defects the backtest uncovered.

## What the capstone added

| Area | Change |
|---|---|
| **Backtest** | Point-in-time test on SEC filings: the agent forecasts at past dates using only what had been filed, and its forecasts are scored against results reported over the next three years. |
| **Monte Carlo DCF** | 10,000 simulated valuations that resample the model's real forecast errors, giving a median, 50% and 80% ranges, and the probability that fair value exceeds the market price. |
| **Frontend** | Monte Carlo card and valuation panel; the frontend source is now part of this repository (`frontend/`). |
| **Fixes** | Five defects in the original system, each with a regression test (below). |
| **Deployment** | Own deployment on Vercel and Render. |

## Findings

### Defects found and fixed

1. **Gemini was reading the wrong part of the 10-K.** The MD&A extractor treated any mention of "Item 7" as a section boundary, including cross-references. For Apple it returned the table of contents, for Microsoft legal boilerplate, for Coca-Cola risk factors. It now accepts only real headings and handles drop caps and cross-reference indexes (Tesla, Intel, Honeywell).
2. **The valuation used figures three years out of date.** The two data sources order fiscal years oppositely, and the code read "the latest year" by position. Debt, cash and interest came from the oldest year, putting Microsoft's fair value $5.89 too high and NVIDIA's $2.04 too low from net debt alone. Values are now read by date.
3. **The confidence threshold was set in four places.** The config said "high"; the pipeline and both reports hard-coded "medium". It is now one setting, and the reports mark exactly the overrides that were applied.
4. **An example value in the prompt anchored Gemini's answers.** The proposal prompt's JSON template contained `"value": 0.28`, and Gemini proposed exactly 28% growth in about half of all cases. A fixed prompt without the example numbers is included and tested side by side.
5. **Each LLM step was labeled with the wrong model.** The step log attached the model of the *previous* Gemini call, so every tag was shifted by one step. Steps are now tagged with the model that actually answered them.

### Backtest results (preliminary: 21 of 30 company-years, 11 companies)

| | Original prompt | Fixed prompt |
|---|---|---|
| Revenue error vs ratio model, years 1 / 2 / 3 | **+5.4 / +9.5 / +13.9** (worse; Holm-adjusted p ≤ 0.031) | +0.6 / +1.8 / +2.8 (no significant difference) |
| Near-term growth proposals exactly 0.28 | 11 of 21 | 1 of 21 |
| "Medium" proposals moving toward the realized value | 35% | 42% |

- As originally deployed, Gemini's adjustments made revenue forecasts significantly worse at every horizon, worse even than assuming no change.
- Removing two example numbers from the prompt accounts for all of that harm (fixed minus original: −4.8, −7.7 and −11.0 points, p ≤ 0.002), but the fixed prompt still does not beat the ratio model.
- Gemini never labeled a proposal "high", and its "medium" proposals were no better than a coin flip, so the confidence threshold does not separate good proposals from bad ones.

Errors are in log points (about percentage points for small errors). Inference uses company-cluster bootstrap intervals and Wilcoxon signed-rank tests on per-company means, Holm-adjusted. Details: [backtest/README.md](backtest/README.md).

### Monte Carlo calibration

The Monte Carlo is calibrated on 159 ratio-model forecasts from 40 companies (fiscal 2019–2022). In a leave-one-company-out test, the intervals contain the realized values about as often as they claim:

| Interval | Revenue, years 1–3 | Net margin, years 1–3 |
|---|---|---|
| 50% | 49.7% | 49.1–49.7% |
| 80% | 78.6–79.2% | 78.6–79.2% |
| 90% | 88.1–89.3% | 88.1–88.7% |

The intervals are wide, because forecast errors across companies in different sectors are large; the old bear/base/bull cases understated that uncertainty by holding revenue and margins fixed.

| | Before: three fixed scenarios | After: Monte Carlo DCF |
|---|---|---|
| What varies | Discount rate, terminal growth and buybacks; revenue and margins fixed | Also revenue and net margin in each forecast year |
| Source of the spread | Fixed adjustments chosen by hand | Measured forecast errors from the backtest |
| Output | Three prices | Median, 50% and 80% ranges |
| Can it be validated? | No | Yes: out-of-sample coverage above |
| Comparison with market | Qualitative | Probability that fair value exceeds the market price |

## How it works

The agent runs a fixed 9-step pipeline. All numerical work is deterministic Python; Gemini is limited to choosing peer companies, reading the 10-K MD&A for forward-looking signals and proposing assumptions, and writing the report narrative.

| Step | Name | What it does |
|---|---|---|
| 1 | `FETCH_FINANCIALS` | Income statement, balance sheet and cash flow (FMP, yfinance fallback); derived ratios |
| 2 | `FETCH_10K` | 10-K from SEC EDGAR; extracts the MD&A section (Item 7) |
| 3 | `FETCH_MACRO` | Fed Funds rate, 10-year Treasury, CPI, GDP growth, unemployment (FRED) |
| 4 | `IDENTIFY_PEERS` | Gemini suggests comparable companies |
| 5 | `FETCH_COMPS` | EV/EBITDA, EV/Revenue and P/E multiples for each peer |
| 6 | `BUILD_PROJECTIONS` | LLM analyst layer adjusts assumptions; 5-year three-statement model |
| 7 | `RUN_DCF` | Free cash flow, Gordon Growth terminal value, blended WACC (CAPM); bear/base/bull and Monte Carlo |
| 8 | `COMPUTE_COMPS_VALUATION` | Comps-implied share prices from median peer multiples |
| 9 | `GENERATE_REPORT` | Report narrative and PDF |

**LLM analyst layer.** Gemini summarizes the MD&A into forward signals, then proposes values for five assumptions (near-term and terminal revenue growth; gross, operating and net margin) with a confidence level. Proposals at or above `MIN_OVERRIDE_CONFIDENCE` in `config.py` are applied, clipped to fixed bounds.

## Project structure

```
agent/      orchestrator (pipeline), Gemini client, assumption analyst, reflector
models/     three-statement model, DCF, Monte Carlo DCF, comparable companies
tools/      data sources: yfinance/FMP, SEC EDGAR, FRED
report/     report text generation and PDF rendering (ReportLab)
backtest/   point-in-time backtest, analysis, Monte Carlo coverage check
            results_baseline/ = calibration data used by the Monte Carlo
frontend/   React + Vite web app
tests/      35 tests on simulated SEC data and a simulated Gemini (no API keys needed)
server.py   FastAPI backend with streaming progress (SSE) and PDF endpoint
cache/      cached results for demo tickers
docs/       course-project technical report, setup guide and presentations
```

## Running locally

Requires Python 3.12 and Node.js.

**Backend**

```bash
pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```
GEMINI_API_KEY=your_key
FRED_API_KEY=your_key
FMP_API_KEY=your_key
SEC_EDGAR_USER_AGENT=YourName your-email@example.com
```

```bash
uvicorn server:app --reload
```

**Frontend** (in a second terminal)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. In development the frontend forwards `/api` requests to the backend on port 8000.

**Tests**

```bash
pytest
```

**Backtest**

```bash
pip install -r requirements-backtest.txt
python -m backtest.run --tickers AAPL MSFT NVDA INTC ORCL NFLX AMZN KO PEP HD COST TSLA JNJ HON LMT --years 2021 2022
python -m backtest.analyze
python -m backtest.run --skip-llm --out backtest/results_baseline   # Monte Carlo calibration data
python -m backtest.mc_coverage backtest/results_baseline
```

Every SEC download and Gemini answer is cached, so results can be re-analyzed without new API calls. The Gemini free tier allows 20 requests per day; the backtest records quota errors as failures and fills them in on the next run.

## Deployment

- **Backend (Render):** build `pip install -r requirements.txt`, start `uvicorn server:app --host 0.0.0.0 --port $PORT`. Environment variables: the four keys above, `PYTHON_VERSION`, and `ALLOWED_ORIGINS` set to the frontend's address (no trailing slash).
- **Frontend (Vercel):** root directory `frontend`, framework Vite, environment variable `VITE_API_URL` set to the backend's address.

## Limitations

- The backtest sample is limited by the Gemini free tier: 15 companies, fiscal 2021–2022, with names masked. Masking hides names, not products, so the model may partly recall outcomes.
- The Monte Carlo pools forecast errors across sectors, so its intervals are calibrated on average rather than for each company.
- The MD&A extractor still misses a few 10-K layouts (IBM, Qualcomm, and single years of Pfizer, Deere and ExxonMobil); none of these companies is in the LLM study.
- A standard DCF does not apply to banks and other financial institutions.

## Documents

- [Course-project technical report](docs/report/technical_report.pdf)
- [Setup guide](docs/report/setup_guide.pdf)
- [Final presentation](docs/presentation/final_presentation.pptx)
- [Pitch deck](docs/presentation/pitch_deck.pptx)
