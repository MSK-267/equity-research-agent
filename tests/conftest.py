"""Test setup: run from the repo root, and never touch the real Gemini API."""

import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# tools.fred_tool builds its client at import and refuses an empty key; give
# tests a placeholder (a real key in .env or the environment takes precedence).
os.environ.setdefault("FRED_API_KEY", "x" * 32)

# agent.gemini_client creates a real API client at import time. Replace it with
# a stub so tests need neither google-genai nor an API key.
fake = types.ModuleType("agent.gemini_client")
fake.GEMINI_MODELS = ["fake-model"]
fake.DEFAULT_TEMPERATURE = None
fake.last_used_model = "fake-model"


def _no_api(*args, **kwargs):
    raise RuntimeError("tests must inject a fake generate() function")


fake.generate_with_fallback = _no_api
sys.modules["agent.gemini_client"] = fake
