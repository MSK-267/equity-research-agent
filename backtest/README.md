# Backtest: does the LLM analyst layer improve forecasts?

The agent builds revenue and margin assumptions from historical ratios, then
lets Gemini adjust them after reading the 10-K MD&A. This backtest measures
whether those adjustments make the forecasts more accurate, using companies'
own later 10-K filings as the answer key.

## Research questions

1. **Accuracy.** Are forecasts with Gemini's overrides closer to realized
   revenue and margins (1, 2 and 3 years ahead) than the ratio model alone?
2. **Calibration.** When Gemini labels a proposal "high" confidence, is it
   more often right than "medium" or "low"?
3. **Look-ahead.** Gemini was trained on data from after these filings. Does it
   do better when it can see the company's name (so it may recall what
   happened) than when the name is masked?
4. **Sanity check.** Does the ratio model beat a naive "no change" forecast?
5. **Prompt anchoring.** The app's proposal prompt shows `"value": 0.28` as an
   example, and in the pilot Gemini proposed exactly 28% near-term growth for
   3 of 6 company-years (including Coca-Cola). Does removing that example
   change the proposals and the forecast accuracy?

## Design

| Element | Choice |
|---|---|
| Sample | 40 large US non-financial companies (`tickers.txt`), as-of fiscal years 2019-2022 |
| Inputs | Point-in-time: only figures filed on or before that year's 10-K date, from SEC XBRL data |
| Outcomes | Revenue and gross, operating and net margin, as first reported in the following 10-Ks |
| Methods compared | Naive, ratio model, ratio model + Gemini overrides at medium+ and at high confidence, each with the original and the fixed (no example value) proposal prompt |
| Prompt comparison | Both prompts receive the same MD&A summary (one summary call, two proposal calls), so only the prompt wording differs |
| LLM | One pinned model (default `gemini-2.5-flash`), temperature 0, the app's own prompts |
| Errors | Revenue: 100 x abs(log(predicted / actual)). Margins: abs. error in percentage points |
| Inference | Paired differences; 95% CIs from a bootstrap that resamples companies; Wilcoxon signed-rank on per-company means; Holm correction; Wilson CIs and Fisher's exact test for calibration |

## Running it

From the repository root, with Python 3.12:

```bash
pip install -r requirements.txt -r requirements-backtest.txt
```

Add to your `.env` file (the SEC requires a real contact in the User-Agent):

```
GEMINI_API_KEY=your_key
SEC_EDGAR_USER_AGENT=Your Name your.email@rutgers.edu
```

1. **Check the data first (no Gemini calls, a few minutes):**
   ```bash
   python -m backtest.run --skip-llm --tickers AAPL MSFT KO --years 2021 2022
   python -m backtest.analyze
   ```
   Open `backtest/results/summary.md` and `cases.csv` to see that cases load.

2. **Full run, company names masked, both prompts (about 490 Gemini calls):**
   ```bash
   python -m backtest.run
   ```
   Each company-year makes three calls: one MD&A summary, then a proposal
   call with each prompt. Use `--prompts original` to test only the app's
   current prompt (about 330 calls).
   On Gemini's free tier the default 4-second pause keeps you under the
   per-minute limit; the daily limit may stop the run partway. Just run the same
   command again later: SEC downloads and Gemini answers are cached, so it only
   makes the calls that are still missing. Cases that hit an API error are
   listed as `llm_error` and retried on the next run.

3. **Look-ahead test (another ~490 calls):**
   ```bash
   python -m backtest.run --conditions masked named
   ```

4. **Analyze:**
   ```bash
   python -m backtest.analyze
   ```

## Monte Carlo DCF calibration

The app's Monte Carlo DCF (`models/monte_carlo.py`) widens the revenue and
net-margin forecasts by resampling the ratio model's real past forecast errors.
Those errors come from a baseline-only backtest, which needs no Gemini calls:

```bash
python -m backtest.run --skip-llm --out backtest/results_baseline
python -m backtest.mc_coverage backtest/results_baseline
```

The first command backtests all 40 default companies for fiscal 2019-2022 and
writes `backtest/results_baseline/forecasts.csv`, the file named by
`MC_CALIBRATION_FILE` in `config.py` (commit it so the app can use it). The
second checks the intervals honestly: for each company, intervals are built
only from the other companies' errors, and the share of that company's
realized values falling inside should match the nominal level (50%, 80%, 90%).
On a first sample of 77 cases from 20 companies, 80% intervals covered
77-79% and 90% intervals 86-88% (slightly thin tails).

Each simulation draw picks one whole past case (its revenue and margin errors
for years 1-3, with year 3 carried to years 4-5), so the correlation between
revenue and margin misses is kept. WACC varies as Normal(WACC, 1 point) and
terminal growth as Uniform(g - 1, g + 1 point), keeping WACC at least 1 point
above growth. The error distribution has fat tails (Intel's 2024 loss,
J&J's 2023 separation gain), so report the median and percentile intervals,
not the mean. With no randomness the simulation reproduces the DCF base price
exactly (tested).

## Outputs (`backtest/results/`)

| File | Contents |
|---|---|
| `summary.md` | All tables and figures, ready to read |
| `forecasts.csv` | Every forecast next to its realized value |
| `errors.csv` | The same rows with error measures |
| `proposals.csv` | Every Gemini proposal with confidence, reasoning and outcome |
| `cases.csv` | Every company-year: used, skipped (and why), or failed |
| `table_*.csv` | Each summary table as a CSV |
| `figures/` | Accuracy by horizon, calibration by confidence |
| `llm_cache/` | Gemini's raw answers per case (keep these: they are your evidence). `*_fixed.json` = fixed prompt |
| `run_config.json` | Settings, model and git commit of the run |

## Limitations to discuss in the write-up

- **Confidence labels.** In the pilot Gemini never used "high" (the prompt
  reserves it for explicit numeric guidance, which 10-Ks rarely give), so the
  "high only" variants may equal the ratio model and the calibration test may
  have little data at that level.
- **Product names.** Masking hides company names, but summaries still mention
  products (Azure, Xbox, Office 365), so well-known companies stay recognizable.

- **Survivorship bias.** The sample is companies that are large today.
- **Masking is partial.** Product names and figures can still identify a company.
- **No earnings-call transcripts.** The app adds the latest transcript; FMP only
  serves current ones, so the backtest uses the MD&A alone.
- **Terminal assumptions.** Terminal growth cannot be scored within three years,
  and terminal-margin overrides only affect years 2+ because margins interpolate
  from the current value.
- **XBRL coverage.** Gross profit is taken from the GrossProfit tag or, if a
  company does not report it (Alphabet, Walmart), revenue minus cost of revenue.
  Fiscal years are labeled by the calendar year in which they end, except that a
  52/53-week year ending in the first week of January counts as the previous year
  (J&J's FY2020 ended January 3, 2021).
- **Ticker changes.** The SEC ticker list is current, not historical. `XOM` now
  maps to a new holding company, so the backtest uses Exxon Mobil Corp's original
  CIK (see `HISTORICAL_CIK` in `sec_data.py`).
- **MD&A extraction** is checked on every 10-K in the sample. Most filings use
  "Item 7" headings; Intel and Honeywell use a cross-reference index instead, and
  their MD&A is found by its title. Gemini answers are cached with a fingerprint
  of the MD&A they were built from and recomputed if the text changes.
- **10-Ks that put the MD&A in an exhibit** give the LLM nothing to read; those
  cases are kept (no override, as in the app) and counted in `summary.md`.

## Tests

```bash
pytest tests
```

The tests use a simulated SEC server (including a restated figure, to prove
no future data leaks into the inputs) and a fake Gemini, so they need no keys
or network.
