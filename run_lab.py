import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests

from ai_researcher import propose_strategy
from engine import evaluate_strategy, load_universe
from lookahead_guard import check_lookahead, compile_signal_fn

GRAVEYARD_PATH = Path("graveyard.json")
SURVIVORS_DIR = Path("survivors")
FOCUS_PATH = Path("focus.txt")


def send_telegram(text: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_ID")
    if not token or not chat_id:
        print("Telegram credentials missing; skipping notification.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(url, json={"chat_id": chat_id, "text": text[:4000]}, timeout=20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--mode", choices=["swing", "intraday"], default="swing")
    parser.add_argument("--ideas", type=int, default=5)
    parser.add_argument("--max-symbols", type=int, default=200)
    args = parser.parse_args()

    graveyard = json.loads(GRAVEYARD_PATH.read_text()) if GRAVEYARD_PATH.exists() else []
    focus_text = FOCUS_PATH.read_text() if FOCUS_PATH.exists() else "Multi-day 20d/60d breakout with TOD-RVOL."

    print(f"Loading Parquet universe ({args.mode} mode) from {args.data_dir}...")
    universe = load_universe(args.data_dir, max_symbols=args.max_symbols)
    sample_sym = next(iter(universe))
    sample_df = universe[sample_sym].loc["2021-01-01":"2024-06-30"]
    print(f"Loaded {len(universe)} symbols with structure features. Guard symbol: {sample_sym}")

    run_summary = []
    survivors_found = []
    hold_unit = "d" if args.mode == "swing" else "b"

    for idx in range(1, args.ideas + 1):
        print(f"\n--- Idea {idx}/{args.ideas} [{args.mode}] ---")
        try:
            proposal = propose_strategy(focus_text, graveyard, mode=args.mode)
        except Exception as e:
            print(f"Gemini error: {e}")
            continue

        name = str(proposal.get("name", f"idea_{idx}")).strip()
        code = proposal.get("code", "")
        sl_atr = float(proposal.get("sl_atr", 1.5))
        tp_atr = float(proposal.get("tp_atr", 3.0))

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": args.mode,
            "name": name,
            "family": proposal.get("family", "unknown"),
            "hypothesis": proposal.get("hypothesis", ""),
            "param_count": proposal.get("param_count", 0),
            "sl_atr": sl_atr,
            "tp_atr": tp_atr,
        }

        try:
            fn = compile_signal_fn(code)
            ok_la, la_msg = check_lookahead(fn, sample_df)
            if not ok_la:
                entry["status"] = "REJECTED_GUARD"
                entry["status_reason"] = la_msg
                graveyard.append(entry)
                GRAVEYARD_PATH.write_text(json.dumps(graveyard, indent=2))
                run_summary.append(f"X {name}: {la_msg}")
                continue

            disc = evaluate_strategy(fn, universe, mode=args.mode, split="discovery", sl_atr=sl_atr, tp_atr=tp_atr)
            entry["discovery"] = disc

            if disc["passed"]:
                oos = evaluate_strategy(fn, universe, mode=args.mode, split="oos", sl_atr=sl_atr, tp_atr=tp_atr)
                entry["oos"] = oos
                entry["status"] = "SURVIVOR"
                entry["status_reason"] = "PASSED_ALL_DISCOVERY_GATES"
                SURVIVORS_DIR.mkdir(exist_ok=True)
                header = (
                    f"# Mode: {args.mode} | Name: {name}\n# Hypothesis: {entry['hypothesis']}\n"
                    f"# SL_ATR: {sl_atr} | TP_ATR: {tp_atr}\n"
                    f"# Discovery: {disc}\n# Sealed OOS: {oos}\n\n"
                    "import numpy as np\nimport pandas as pd\n\n"
                )
                (SURVIVORS_DIR / f"{args.mode}_{name}.py").write_text(header + code + "\n")
                survivors_found.append(entry)
                run_summary.append(
                    f"SURVIVOR {name} | Disc PF {disc['net_pf']} (Stress {disc['stress_pf']}) | OOS PF {oos['net_pf']}"
                )
            else:
                entry["status"] = "FAILED_GATES"
                entry["status_reason"] = "; ".join(disc["fail_reasons"])
                run_summary.append(
                    f"- {name}: PF {disc['net_pf']}, Stress {disc['stress_pf']}, "
                    f"Hold {disc['avg_hold']}{hold_unit}, T/yr {disc['trades_per_year']}, Folds {disc['folds_passed']}/5"
                )
        except Exception as e:
            entry["status"] = "RUNTIME_ERROR"
            entry["status_reason"] = str(e)
            run_summary.append(f"ERR {name}: {e}")

        graveyard.append(entry)
        GRAVEYARD_PATH.write_text(json.dumps(graveyard, indent=2))

    msg = (
        f"AI Strategy Lab [{args.mode.upper()}] ({len(run_summary)} tested, {len(survivors_found)} survivors)\n"
        + "\n".join(run_summary)
    )
    print("\n" + msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
