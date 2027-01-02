import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests

from ai_researcher import propose_strategy
from lookahead_guard import check_lookahead, compile_score_fn
from panel_engine import (
    DISCOVERY_END,
    evaluate_panel_strategy,
    get_benchmark_stats,
    load_panel,
    slice_panel_dates,
)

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
    parser.add_argument("--ideas", type=int, default=8)
    parser.add_argument("--max-symbols", type=int, default=200)
    args = parser.parse_args()

    graveyard = json.loads(GRAVEYARD_PATH.read_text()) if GRAVEYARD_PATH.exists() else []
    focus_text = FOCUS_PATH.read_text() if FOCUS_PATH.exists() else "Cross-sectional NIFTY 200 multi-day alpha."

    print(f"Building daily cross-sectional panel (with 09:30 IST fills) from {args.data_dir}...")
    full_panel = load_panel(args.data_dir, max_symbols=args.max_symbols)
    disc_panel = slice_panel_dates(full_panel, "2020-01-01", DISCOVERY_END)

    b_disc = get_benchmark_stats(full_panel, "discovery")
    b_oos = get_benchmark_stats(full_panel, "oos")
    bench_line = (
        f"NIFTYBEES Bench | Disc: {b_disc['cagr']}% (Sh {b_disc['sharpe']}) "
        f"| OOS: {b_oos['cagr']}% (Sh {b_oos['sharpe']})"
    )
    print(bench_line)

    run_summary = []
    confirmed_survivors = []

    for idx in range(1, args.ideas + 1):
        valid_count = sum(1 for g in graveyard if "discovery" in g)
        action = "mutate" if (valid_count >= 2 and idx % 2 == 0) else "explore"
        print(f"\n--- Idea {idx}/{args.ideas} [{action.upper()}] ---")

        try:
            proposal = propose_strategy(focus_text, graveyard, action=action)
        except Exception as e:
            print(f"Gemini error: {e}")
            continue

        name = str(proposal.get("name", f"idea_{idx}")).strip()
        code = proposal.get("code", "")
        top_k = int(proposal.get("top_k", 10))
        reb_days = int(proposal.get("rebalance_days", 5))
        use_gate = bool(proposal.get("use_regime_gate", True))

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "name": name,
            "family": proposal.get("family", "unknown"),
            "action": action,
            "parent": proposal.get("parent"),
            "hypothesis": proposal.get("hypothesis", ""),
            "param_count": proposal.get("param_count", 0),
            "top_k": top_k,
            "rebalance_days": reb_days,
            "use_regime_gate": use_gate,
            "code": code,
        }

        try:
            fn = compile_score_fn(code)
            ok_la, la_msg = check_lookahead(fn, disc_panel)
            if not ok_la:
                entry["status"] = "REJECTED_GUARD"
                entry["status_reason"] = la_msg
                entry.pop("code", None)
                graveyard.append(entry)
                GRAVEYARD_PATH.write_text(json.dumps(graveyard, indent=2))
                run_summary.append(f"X {name}: {la_msg}")
                continue

            disc = evaluate_panel_strategy(
                fn, full_panel, split="discovery",
                top_k=top_k, rebalance_days=reb_days, use_regime_gate=use_gate,
            )
            entry["discovery"] = disc

            if disc["passed"]:
                oos = evaluate_panel_strategy(
                    fn, full_panel, split="oos",
                    top_k=top_k, rebalance_days=reb_days, use_regime_gate=use_gate,
                )
                # OOS confirmation: beats NIFTYBEES by >= +3% CAGR and Sharpe >= 0.60
                oos_ok = (oos["stress_sharpe"] >= 0.60) and (oos["excess_cagr"] >= 3.0)
                if oos_ok:
                    entry["status"] = "CONFIRMED_SURVIVOR"
                    entry["status_reason"] = "PASSED_DISC_OFFSETS_AND_OOS"
                    SURVIVORS_DIR.mkdir(exist_ok=True)
                    header = (
                        f"# Name: {name} | TopK: {top_k} | Reb: {reb_days}d | RegimeGate: {use_gate}\n"
                        f"# Hypothesis: {entry['hypothesis']}\n"
                        f"# Discovery: {disc}\n# Sealed OOS: {oos}\n\n"
                        "import numpy as np\nimport pandas as pd\n\n"
                    )
                    (SURVIVORS_DIR / f"{name}.py").write_text(header + code + "\n")
                    confirmed_survivors.append(entry)
                    run_summary.append(
                        f"CONFIRMED {name} | Disc Sh {disc['net_sharpe']} (ExCAGR +{disc['excess_cagr']}%) "
                        f"| OOS Sh {oos['net_sharpe']} (CAGR {oos['net_cagr']}%, Ex +{oos['excess_cagr']}%)"
                    )
                else:
                    entry["status"] = "OVERFIT_OOS_FAIL"
                    entry["status_reason"] = "PASSED_DISC_FAILED_OOS"
                    run_summary.append(
                        f"OVERFIT {name} | Disc Sh {disc['net_sharpe']} (Ex +{disc['excess_cagr']}%) "
                        f"| OOS Sh {oos['net_sharpe']} (CAGR {oos['net_cagr']}%)"
                    )
            else:
                entry["status"] = "FAILED_GATES"
                entry["status_reason"] = "; ".join(disc["fail_reasons"])
                if disc["stress_sharpe"] < 1.0:
                    entry.pop("code", None)
                run_summary.append(
                    f"- {name} [{action[0].upper()}]: Sh {disc['net_sharpe']} (Str {disc['stress_sharpe']}), "
                    f"ExCAGR {disc['excess_cagr']}%, IR {disc['info_ratio']}, Folds {disc['folds_passed']}/5"
                )
        except Exception as e:
            entry["status"] = "RUNTIME_ERROR"
            entry["status_reason"] = str(e)
            entry.pop("code", None)
            run_summary.append(f"ERR {name}: {e}")

        graveyard.append(entry)
        GRAVEYARD_PATH.write_text(json.dumps(graveyard, indent=2))

    msg = (
        f"Panel Lab ({len(run_summary)} tested, {len(confirmed_survivors)} confirmed)\n"
        f"{bench_line}\n"
        + "\n".join(run_summary)
    )
    print("\n" + msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
