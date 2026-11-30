import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
FRED_API_KEY = os.getenv("FRED_API_KEY")
SEC_EDGAR_USER_AGENT = os.getenv("SEC_EDGAR_USER_AGENT", "EquityAgent your-email@example.com")

# Gemini model fallback chain (primary → backup1 → backup2)
GEMINI_MODELS = [
    "gemini-3-flash-preview",          # Primary: Gemini 3 Flash
    "gemini-3.1-flash-lite-preview",   # Backup 1: Gemini 3.1 Flash Lite
    "gemini-2.5-flash",                # Backup 2: Gemini 2.5 Flash
]
GEMINI_MODEL = GEMINI_MODELS[0]  # default for simple references

# DCF defaults
DEFAULT_PROJECTION_YEARS = 5
DEFAULT_TERMINAL_GROWTH_RATE = 0.025
DEFAULT_DISCOUNT_RATE = 0.10

# Analyst layer: minimum Gemini confidence level to override ratio-derived assumptions
# Options: "low", "medium", "high". Higher = more conservative (trust ratios more).
# This is the single setting: the pipeline, the markdown report and the PDF all
# read it. "medium" is what the app has always applied in practice (and what the
# technical report describes); it was previously hard-coded in the orchestrator
# while this file said "high".
MIN_OVERRIDE_CONFIDENCE = "medium"

# Monte Carlo DCF: backtest forecasts whose measured errors calibrate the
# simulation (python -m backtest.run --skip-llm --out backtest/results_baseline).
# If the file is missing, the app skips the simulation and reports bear/base/bull only.
MC_CALIBRATION_FILE = "backtest/results_baseline/forecasts.csv"
