import json
import os
import time
from google import genai
from google.genai import types

BASE_PROMPT = """You are a quantitative researcher designing low-parameter NSE NIFTY 200 strategies on 5-minute data with pre-built daily market structure.
Rules:
1. Write ONE pure Python function `def generate_signals(df):` using ONLY `np` and `pd` (already in scope; NEVER write import statements, NEVER use `pd.time` — use `df['bar_min']` which is integer minutes since midnight, e.g. 9:30 AM = 570, 2:30 PM = 870).
2. Available pre-built strictly causal columns in `df`:
   - Price/Vol: `open`, `high`, `low`, `close`, `volume`, `nifty_close`, `bar_min`
   - Multi-day Structure (shifted 1 day): `pdc`, `pdh`, `pdl`, `high_20d`, `low_20d`, `high_60d`, `daily_sma20`, `daily_sma50`, `above_20d_sma`, `above_50d_sma`, `daily_atr14`
   - Intraday Participation & Levels: `gap_pct`, `tod_rvol`, `vwap`, `or_high`, `or_low`
3. STRICTLY NO LOOKAHEAD: never use negative shifts, future bars, full-sample quantiles/z-scores, or whole-day groupby transforms.
4. Max 3 free numeric parameters. Require stock-in-play selectivity (e.g. `tod_rvol >= 2.0` or fresh 20d/60d breakout + daily trend) so trades/year stays selective, NOT 5,000+ noisy trades.
5. Return valid JSON with keys: `name` (snake_case), `family`, `hypothesis`, `param_count` (int), `sl_atr` (float 1.0-3.0), `tp_atr` (float 1.5-6.0), `code` (string)."""

MODE_NOTES = {
    "swing": "\nMODE = SWING (NSE CNC Delivery, Long-Only, 2-10 day hold, 40 bps round-trip cost): Return `1` for long entry triggers, `0` for no action (optional `-1` to exit an existing long early). Engine applies `sl_atr * daily_atr14` stop and `tp_atr * daily_atr14` target. Target 100-800 trades/year.",
    "intraday": "\nMODE = INTRADAY (NSE MIS, Long/Short, 15:15 IST square-off, 15.3 bps cost): Return `1` (long entry), `-1` (short entry), `0` (no trigger). Engine applies `sl_atr * 5m_ATR` stop and `tp_atr * 5m_ATR` target. Target 150-1000 trades/year.",
}


def propose_strategy(focus_text: str, graveyard: list[dict], mode: str = "swing", model: str | None = None) -> dict:
    api_key = os.environ["GEMINI_API_KEY"]
    model_name = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    recent_failures = [
        {
            "name": g.get("name"),
            "mode": g.get("mode"),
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
        "Propose ONE genuinely distinct, high-selectivity structural hypothesis and return the JSON."
    )

    last_err = None
    for attempt, delay in enumerate((5, 15, 30, 45), start=1):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=BASE_PROMPT + MODE_NOTES[mode],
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
