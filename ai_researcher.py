import json
import os
import time
from google import genai
from google.genai import types

SYSTEM_PROMPT = """You are an institutional quantitative researcher designing cross-sectional multi-day equity strategies on NSE NIFTY 200.
Rules:
1. Write ONE pure Python function `def score_universe(panel):` using ONLY `np` and `pd` (already imported; NEVER write import statements).
2. `panel` is a dict of strictly causal daily DataFrames (`dates x symbols`) and Series (`dates`):
   - DataFrames: `close`, `open`, `high`, `low`, `volume`, `ret_1d`, `ret_3d`, `ret_5d`, `ret_20d`, `ret_60d`, `overnight_ret`, `intraday_ret`, `vol_20d`, `vol_60d`, `rvol_20d`, `dist_high_60d`
   - Series (1D): `nifty_close`, `nifty_above_50d`, `nifty_above_200d`, `nifty_3d_gate`
3. Return a `pd.DataFrame` with the EXACT same index & columns as `panel['close']`. Higher positive score = higher rank; `<= 0` or `NaN` = ineligible (do not buy).
4. Cross-sectional operations across stocks on the same day use `axis=1` (e.g., `df.rank(axis=1, pct=True)` or `.sub(df.mean(axis=1), axis=0)`).
5. STRICTLY NO LOOKAHEAD: never use negative shifts or full-sample `axis=0` means/stds/quantiles without `.rolling()`.
6. Max 4 free numeric parameters. Focus on clean institutional anomalies: risk-adjusted momentum, overnight-vs-intraday return decomposition, volatility compression, or short-horizon pullback inside an uptrend.
7. Return valid JSON with keys: `name` (snake_case), `family`, `mode` ("explore" or "mutate"), `parent` (string or null), `hypothesis`, `param_count` (int), `top_k` (int 5-15), `rebalance_days` (int 3-20), `use_regime_gate` (bool), `code` (string)."""


def propose_strategy(
    focus_text: str,
    graveyard: list[dict],
    action: str = "explore",
    model: str | None = None,
) -> dict:
    api_key = os.environ["GEMINI_API_KEY"]
    model_name = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    valid = [g for g in graveyard if "discovery" in g and g.get("code")]
    top_parents = sorted(valid, key=lambda x: x["discovery"].get("stress_sharpe", -99), reverse=True)[:3]

    parent_summary = [
        {
            "name": p["name"],
            "family": p.get("family"),
            "top_k": p.get("top_k"),
            "rebalance_days": p.get("rebalance_days"),
            "use_regime_gate": p.get("use_regime_gate"),
            "discovery": p["discovery"],
            "code": p["code"],
        }
        for p in top_parents
    ]

    recent_tested = [
        {
            "name": g.get("name"),
            "family": g.get("family"),
            "stress_sharpe": g.get("discovery", {}).get("stress_sharpe"),
            "fail": g.get("status_reason"),
        }
        for g in graveyard[-25:]
    ]

    if action == "mutate" and parent_summary:
        directive = (
            "TASK: MUTATE & IMPROVE one of the TOP PARENTS below. Diagnose its weak folds, turnover, or drawdown "
            "and make ONE clean structural improvement (do not just nudge a constant by 5%)."
        )
    else:
        directive = "TASK: EXPLORE a genuinely distinct cross-sectional alpha family not yet tested in the graveyard."

    user_prompt = (
        f"{directive}\n\n"
        f"RESEARCH FOCUS:\n{focus_text.strip()}\n\n"
        f"TOP PARENTS SO FAR (Discovery Only):\n{json.dumps(parent_summary, indent=2)}\n\n"
        f"RECENT GRAVEYARD (DO NOT REPEAT):\n{json.dumps(recent_tested, indent=2)}\n\n"
        "Return valid JSON only."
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
                    temperature=0.75,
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
