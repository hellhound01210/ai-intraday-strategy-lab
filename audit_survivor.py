import argparse
import os
import numpy as np
import pandas as pd
import requests

from panel_engine import (
    DISCOVERY_END,
    DISCOVERY_START,
    OOS_START,
    _simulate_offset,
    get_benchmark_stats,
    load_panel,
    slice_panel_dates,
)


def send_telegram(text: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_ID")
    if not token or not chat_id:
        return
    requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text[:4000]},
        timeout=20,
    )


def make_scorer(w_acc: float, w_comp: float, w_tr: float, clip_on: float | None = None):
    def score_universe(panel):
        overnight = panel["overnight_ret"]
        if clip_on is not None:
            overnight = overnight.clip(-clip_on, clip_on)
        accum = overnight.rolling(10, min_periods=5).mean()
        comp = 1.0 / ((panel["vol_20d"] / panel["vol_60d"]) + 1e-8)
        trend = panel["ret_60d"]

        score = (
            accum.rank(axis=1, pct=True) * w_acc
            + comp.rank(axis=1, pct=True) * w_comp
            + trend.rank(axis=1, pct=True) * w_tr
        )
        return score.multiply(panel["nifty_3d_gate"], axis=0)

    return score_universe


def run_all_offsets(score_fn, full_panel: dict, split: str, reb_days: int = 10, top_k: int = 10) -> list[dict]:
    if split == "discovery":
        eval_panel = slice_panel_dates(full_panel, "2020-01-01", DISCOVERY_END)
        mask = eval_panel["close"].index >= pd.Timestamp(DISCOVERY_START)
    else:
        eval_panel = full_panel
        mask = eval_panel["close"].index >= pd.Timestamp(OOS_START)

    scores = score_fn(eval_panel).astype(np.float64).values
    vol_20 = eval_panel["vol_20d"].values
    exec_px = eval_panel["exec_0930"].values
    gate = eval_panel["nifty_3d_gate"].values

    exec_ret = np.zeros_like(exec_px)
    valid_px = (exec_px[:-1] > 0) & np.isfinite(exec_px[:-1]) & np.isfinite(exec_px[1:])
    exec_ret[:-1] = np.where(valid_px, (exec_px[1:] / exec_px[:-1]) - 1.0, 0.0)
    exec_ret = np.clip(exec_ret, -0.25, 0.25)

    nc = eval_panel["nifty_close"].values
    nifty_ret = np.zeros_like(nc)
    valid_n = (nc[:-1] > 0) & np.isfinite(nc[:-1]) & np.isfinite(nc[1:])
    nifty_ret[:-1] = np.where(valid_n, (nc[1:] / nc[:-1]) - 1.0, 0.0)

    out = []
    for off in range(reb_days):
        out.append(
            _simulate_offset(
                scores, vol_20, exec_px, exec_ret, nifty_ret, gate, mask,
                top_k=top_k, rebalance_days=reb_days, use_regime_gate=True, offset=off,
            )
        )
    return out


def summarize_offsets(results: list[dict], label: str) -> str:
    sh = [r["net_sharpe"] for r in results]
    ssh = [r["stress_sharpe"] for r in results]
    cg = [r["net_cagr"] for r in results]
    dd = [r["max_dd_pct"] for r in results]
    pos = sum(1 for c in cg if c > 4.13)
    return (
        f"{label}: Med Sh {np.median(sh):.2f} (Min {min(sh):.2f}, Max {max(sh):.2f}) | "
        f"Med StrSh {np.median(ssh):.2f} | Med CAGR {np.median(cg):.2f}% (Min {min(cg):.2f}%) | "
        f"Worst DD {max(dd):.1f}% | BeatBench {pos}/{len(results)}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    full_panel = load_panel(args.data_dir, max_symbols=200)
    b_disc = get_benchmark_stats(full_panel, "discovery")
    b_oos = get_benchmark_stats(full_panel, "oos")

    lines = [
        "FORENSIC AUDIT: overnight_momentum_compression (Top10, Reb10d, 10 Offsets)",
        f"NIFTYBEES | Disc: {b_disc['cagr']}% (Sh {b_disc['sharpe']}) | OOS: {b_oos['cagr']}% (Sh {b_oos['sharpe']})",
        "",
        "1) 10-OFFSET FULL AUDIT (40/30/30):",
        summarize_offsets(run_all_offsets(make_scorer(0.4, 0.3, 0.3), full_panel, "discovery"), "  DISC"),
        summarize_offsets(run_all_offsets(make_scorer(0.4, 0.3, 0.3), full_panel, "oos"), "  OOS "),
        "",
        "2) OUTLIER WINSORIZATION (overnight_ret clipped +-10%):",
        summarize_offsets(run_all_offsets(make_scorer(0.4, 0.3, 0.3, clip_on=0.10), full_panel, "oos"), "  OOS "),
        "",
        "3) FACTOR ABLATION (OOS 10-Offset Median):",
    ]

    variants = [
        ("Equal 33/33/33", (1 / 3, 1 / 3, 1 / 3)),
        ("Overnight Only", (1.0, 0.0, 0.0)),
        ("Compress Only ", (0.0, 1.0, 0.0)),
        ("Trend60d Only ", (0.0, 0.0, 1.0)),
        ("No Overnight  ", (0.0, 0.5, 0.5)),
    ]
    for vname, (wa, wc, wt) in variants:
        res = run_all_offsets(make_scorer(wa, wc, wt), full_panel, "oos")
        lines.append(summarize_offsets(res, f"  {vname}"))

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
