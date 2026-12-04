"""FastAPI backend for the Autonomous Equity Research Agent."""

import os
import json
import asyncio
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from agent.orchestrator import run_analysis

app = FastAPI(title="Equity Research Agent API")

# CORS: allow Vercel frontend in production, localhost in dev
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")]
print(f"[server] CORS allowed origins: {ALLOWED_ORIGINS}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalysisRequest(BaseModel):
    ticker: str


def serialize_result(data: dict) -> dict:
    """Convert DataFrames, numpy types, and NaN/Inf to JSON-safe formats."""
    import math

    def clean_value(v):
        """Recursively clean a single value."""
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        if isinstance(v, dict):
            return {k: clean_value(val) for k, val in v.items()}
        if isinstance(v, list):
            return [clean_value(item) for item in v]
        if hasattr(v, "item"):  # numpy scalar
            val = v.item()
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                return None
            return val
        return v

    out = {}
    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            out[k] = {
                "columns": list(v.columns),
                "index": [str(i) for i in v.index],
                "data": [[clean_value(cell) for cell in row] for row in v.fillna("N/A").values.tolist()],
            }
        elif isinstance(v, dict):
            out[k] = clean_value(v)
        else:
            out[k] = clean_value(v)
    return out


# In-memory cache of last result per ticker - avoids re-running for PDF download
_result_cache: dict = {}


@app.post("/api/analyze")
async def analyze(req: AnalysisRequest):
    """Run full analysis (non-streaming). Returns complete result."""
    ticker = req.ticker.upper().strip()
    if not ticker or len(ticker) > 10:
        raise HTTPException(400, "Invalid ticker")

    steps = []

    def on_progress(step_num, action, reason, model_used=None):
        entry = {"step": step_num, "action": action, "reason": reason, "model": model_used}
        # A step is reported once when it starts and again, with its model,
        # when an LLM step finishes: keep one entry per step.
        if steps and steps[-1]["step"] == step_num:
            steps[-1] = entry
        else:
            steps.append(entry)

    result = run_analysis(ticker, progress_callback=on_progress)
    _result_cache[ticker] = result
    return {"ticker": ticker, "steps": steps, "result": serialize_result(result)}


@app.get("/api/analyze/stream/{ticker}")
async def analyze_stream(ticker: str):
    """SSE endpoint: streams step-by-step progress in real-time, then final result."""
    ticker = ticker.upper().strip()
    if not ticker or len(ticker) > 10:
        raise HTTPException(400, "Invalid ticker")

    async def event_generator():
        queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def on_progress(step_num, action, reason, model_used=None):
            """Called from the worker thread - put step onto async queue."""
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "step", "step": step_num, "action": action, "reason": reason, "model": model_used}),
                loop,
            )

        def run_blocking():
            return run_analysis(ticker, progress_callback=on_progress)

        # Start analysis in background thread
        future = loop.run_in_executor(None, run_blocking)

        # Yield steps as they arrive
        while True:
            # Check if analysis is done
            if future.done():
                # Drain any remaining steps
                while not queue.empty():
                    step = await queue.get()
                    yield f"data: {json.dumps(step)}\n\n"
                break

            # Wait briefly for a step, then check again
            try:
                step = await asyncio.wait_for(queue.get(), timeout=0.5)
                yield f"data: {json.dumps(step)}\n\n"
            except asyncio.TimeoutError:
                continue

        # Get the result (already done at this point)
        result = future.result()
        _result_cache[ticker] = result

        # Check for pipeline-level error
        if "error" in result:
            yield f"data: {json.dumps({'type': 'error', 'message': result['error']})}\n\n"

        # Emit final result
        yield f"data: {json.dumps({'type': 'result', 'ticker': ticker, 'result': serialize_result(result)}, default=str)}\n\n"
        token_usage = result.get("token_usage", {})
        yield f"data: {json.dumps({'type': 'done', 'token_usage': token_usage})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/api/report/pdf")
async def report_pdf(req: AnalysisRequest):
    """Generate PDF from the cached analysis result. Must have run /api/analyze first."""
    import traceback
    ticker = req.ticker.upper().strip()
    if not ticker or len(ticker) > 10:
        raise HTTPException(400, "Invalid ticker")

    result = _result_cache.get(ticker)
    if not result:
        result = run_analysis(ticker)
        _result_cache[ticker] = result

    try:
        from report.pdf_report import generate_pdf_report
    except ImportError as e:
        raise HTTPException(500, f"PDF module not found: {e}. Check report/pdf_report.py exists.")

    try:
        pdf_bytes = generate_pdf_report(result)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[server] PDF generation exception:\n{tb}")
        raise HTTPException(500, f"PDF generation exception: {str(e)}")

    if not pdf_bytes:
        raise HTTPException(500, (
            "PDF generation returned empty. "
            "Ensure xhtml2pdf is in requirements.txt and Render has been redeployed."
        ))

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{ticker}_equity_research.pdf"'},
    )


@app.head("/api/health")
@app.get("/api/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)