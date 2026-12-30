import json
import os
import time
from google import genai
from google.genai import types

SYSTEM_PROMPT = """You are a quantitative researcher designing low-parameter NSE 5-minute intraday strategies.
Rules:
1. Write a single pure Python function `def generate_signals(df):` using ONLY `np` and `pd` (already imported in scope; do not write import statements).
2. `df` has DatetimeIndex (IST, 5-minute bars) and columns: `open`, `high`, `low`, `close`, `volume`, `nifty_close`.
3. Return a `pd.Series` indexed by `df.index` containing ENTRY TRIGGERS ONLY: 1 (enter long), -1 (enter short), 0 (no trigger). The backtest engine automatically holds each trade until ATR Stop-Loss (`sl_atr`), ATR Take-Profit (`tp_atr`), opposite signal, or 15:15 IST square-off.
4. STRICTLY NO LOOKAHEAD: never use negative shifts, future bars, full-sample quantiles/z-scores, or `groupby(date).transform('max'/'min'/'mean')` over the whole day (use `.expanding()` or `.cummax()`/`.cummin()` within each day instead).
5. Max 3 free numeric parameters. Focus on selective, high-convexity setups (150-2000 trades/year across 200 stocks) that can overcome 15.3-25 bps round-trip NSE MIS friction.
6. Return valid JSON with keys: `name` (snake_case), `family`, `hypothesis`, `param_count` (int), `sl_atr` (float 1.0-3.0), `tp_atr` (float 1.5-6.0), `code` (string)."""


def propose_strategy(focus_text: str, graveyard: list[dict], model: str | None = None) -> dict:
    api_key = os.environ["GEMINI_API_KEY"]
    model_name = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    recent_failures = [
        {
            "name": g.get("name"),
            "family": g.get("family"),
            "net_pf": g.get("discovery", {}).get("net_pf"),
            "trades_per_year": g.get("discovery", {}).get("trades_per_year"),
            "fail": g.get("status_reason"),
        }
        for g in graveyard[-30:]
    ]

    user_prompt = (
        f"CURRENT RESEARCH FOCUS:\n{focus_text.strip()}\n\n"
        f"RECENT TESTED/FAILED GRAVEYARD (DO NOT REPEAT THESE):\n"
        f"{json.dumps(recent_failures, indent=2)}\n\n"
        "Propose ONE genuinely distinct intraday hypothesis and return the JSON."
    )

    last_err = None
    for attempt, delay in enumerate((5, 15, 30, 45), start=1):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.8,
                ),
            )
            return json.loads(resp.text)
        except Exception as e:
            last_err = e
            msg = str(e)
            if any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                print(f"Transient Gemini error (attempt {attempt}/4), retrying in {delay}s...")
                time.sleep(delay)
                continue
            raise

    raise last_err
