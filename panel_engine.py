from pathlib import Path
import numpy as np
import pandas as pd

DISCOVERY_START = "2021-01-01"
DISCOVERY_END = "2024-06-30"
OOS_START = "2024-07-01"

BASE_ONEWAY_BPS = 20.0    # 40 bps round-trip NSE CNC + slippage
STRESS_ONEWAY_BPS = 30.0  # 60 bps round-trip stress test
LIQUID_DAILY_YIELD = 0.06 / 252.0
MAX_SINGLE_WEIGHT = 0.25
TARGET_PORT_VOL = 0.18    # 18% annualized volatility target
MIN_EXPOSURE_FLOOR = 0.25

KILL_GATES = {
    "min_net_sharpe": 1.35,
    "min_stress_sharpe": 1.15,
    "min_excess_cagr": 8.0,      # Must beat NIFTYBEES by >= +8%/yr in Discovery
    "min_info_ratio": 0.70,      # Risk-adjusted alpha over NIFTYBEES
    "max_dd_pct": 22.0,
    "min_folds_passed": 4,       # Out of 5 chronological folds
    "max_annual_turnover": 35.0,
    "min_worst_offset_sharpe": 0.95,
}


def _normalize_5m(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    dt_col = next((c for c in ("datetime", "timestamp", "date", "time") if c in df.columns), None)
    if dt_col is not None:
        df.index = pd.to_datetime(df[dt_col])
        df = df.drop(columns=[dt_col])
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)

    req = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in req):
        return pd.DataFrame()
    df = df[req].astype(np.float64).sort_index()
    return df[~df.index.duplicated(keep="last")]


def _compress_to_daily(df5m: pd.DataFrame) -> pd.DataFrame:
    dates = df5m.index.normalize()
    mins = df5m.index.hour * 60 + df5m.index.minute
    daily = df5m.groupby(dates).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    after_930 = df5m.loc[mins >= 9 * 60 + 30]
    exec_0930 = after_930.groupby(after_930.index.normalize())["open"].first()
    daily["exec_0930"] = exec_0930.reindex(daily.index).fillna(daily["open"])
    return daily


def load_panel(data_dir: str, max_symbols: int = 200) -> dict:
    root = Path(data_dir)
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    daily_map = {}
    nifty_daily = None

    for fp in files:
        sym = fp.stem.upper()
        df5m = _normalize_5m(pd.read_parquet(fp))
        if len(df5m) < 5000:
            continue
        ddf = _compress_to_daily(df5m)
        if "NIFTYBEES" in sym:
            nifty_daily = ddf["close"]
        else:
            daily_map[sym] = ddf
        if len(daily_map) >= max_symbols and nifty_daily is not None:
            break

    all_dates = sorted(set().union(*(d.index for d in daily_map.values())))
    idx = pd.DatetimeIndex(all_dates)
    syms = sorted(daily_map.keys())

    def _mat(col: str) -> pd.DataFrame:
        return pd.DataFrame({s: daily_map[s][col].reindex(idx) for s in syms}, index=idx, dtype=np.float64)

    close = _mat("close")
    open_ = _mat("open")
    high = _mat("high")
    low = _mat("low")
    volume = _mat("volume")
    exec_0930 = _mat("exec_0930")

    prev_close = close.shift(1)
    ret_1d = close.pct_change(1)
    overnight_ret = (open_ / prev_close) - 1.0
    intraday_ret = (close / open_) - 1.0
    vol_20d = ret_1d.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    vol_60d = ret_1d.rolling(60, min_periods=20).std() * np.sqrt(252.0)
    rvol_20d = (volume / volume.rolling(20, min_periods=10).mean().replace(0, np.nan)).clip(upper=20.0)
    dist_high_60d = (close / high.rolling(60, min_periods=20).max()) - 1.0

    nifty_close = nifty_daily.reindex(idx).ffill() if nifty_daily is not None else close.mean(axis=1)
    nifty_sma50 = nifty_close.rolling(50, min_periods=20).mean()
    nifty_sma200 = nifty_close.rolling(200, min_periods=60).mean()
    nifty_above_50d = (nifty_close > nifty_sma50).astype(np.float64)
    nifty_above_200d = (nifty_close > nifty_sma200).astype(np.float64)
    nifty_3d_gate = (nifty_above_200d.rolling(3, min_periods=1).min() == 1.0).astype(np.float64)

    return {
        "close": close, "open": open_, "high": high, "low": low,
        "volume": volume, "exec_0930": exec_0930,
        "ret_1d": ret_1d, "ret_3d": close.pct_change(3), "ret_5d": close.pct_change(5),
        "ret_20d": close.pct_change(20), "ret_60d": close.pct_change(60),
        "overnight_ret": overnight_ret, "intraday_ret": intraday_ret,
        "vol_20d": vol_20d, "vol_60d": vol_60d, "rvol_20d": rvol_20d,
        "dist_high_60d": dist_high_60d,
        "nifty_close": nifty_close, "nifty_above_50d": nifty_above_50d,
        "nifty_above_200d": nifty_above_200d, "nifty_3d_gate": nifty_3d_gate,
    }


def slice_panel_dates(panel: dict, start: str, end: str | None = None) -> dict:
    if end is None:
        return {k: v.loc[start:].copy() for k, v in panel.items()}
    return {k: v.loc[start:end].copy() for k, v in panel.items()}


def _sharpe(r: np.ndarray) -> float:
    s = np.std(r)
    return float(np.mean(r) / s * np.sqrt(252.0)) if s > 1e-12 else 0.0


def _cagr(r: np.ndarray) -> float:
    if len(r) < 20:
        return 0.0
    eq = float(np.prod(1.0 + r))
    return (eq ** (252.0 / len(r)) - 1.0) * 100.0


def get_benchmark_stats(full_panel: dict, split: str = "discovery") -> dict:
    nc = full_panel["nifty_close"]
    sub = nc.loc[DISCOVERY_START:DISCOVERY_END] if split == "discovery" else nc.loc[OOS_START:]
    r = sub.pct_change().dropna().values
    return {"cagr": round(_cagr(r), 2), "sharpe": round(_sharpe(r), 3)}


def _simulate_offset(
    scores: np.ndarray,
    vol_20: np.ndarray,
    exec_px: np.ndarray,
    exec_ret: np.ndarray,
    nifty_ret: np.ndarray,
    gate: np.ndarray,
    mask: np.ndarray,
    top_k: int,
    rebalance_days: int,
    use_regime_gate: bool,
    offset: int = 0,
) -> dict:
    n_days, n_syms = scores.shape
    w_cur = np.zeros(n_syms, dtype=np.float64)
    net_rets, stress_rets, bench_rets, turnovers, invested = [], [], [], [], []
    all_hist_rets = []

    for t in range(n_days - 2):
        should_reb = ((t - offset) % rebalance_days == 0)
        force_exit = (use_regime_gate and gate[t] == 0.0 and w_cur.sum() > 0)

        if should_reb or force_exit:
            w_new = np.zeros(n_syms, dtype=np.float64)
            if (not use_regime_gate) or (gate[t] == 1.0):
                sc = scores[t]
                v = vol_20[t]
                eligible = np.where(
                    np.isfinite(sc) & (sc > 0.0) & np.isfinite(v) & (v > 0.05) & np.isfinite(exec_px[t + 1])
                )[0]
                if len(eligible) > 0:
                    ranked = eligible[np.argsort(sc[eligible])[::-1]]
                    top_2k = set(ranked[: top_k * 2].tolist())
                    held = [j for j in np.where(w_cur > 1e-6)[0].tolist() if j in top_2k]
                    adds = [j for j in ranked.tolist() if j not in held][: max(0, top_k - len(held))]
                    selected = np.array(held + adds, dtype=np.int64)

                    if len(selected) > 0:
                        inv_v = 1.0 / v[selected]
                        w = inv_v / np.sum(inv_v)
                        w = np.minimum(w, MAX_SINGLE_WEIGHT)

                        if len(all_hist_rets) >= 15:
                            p_vol = float(np.std(all_hist_rets[-20:])) * np.sqrt(252.0)
                            vol_scale = float(np.clip(TARGET_PORT_VOL / max(p_vol, 0.05), MIN_EXPOSURE_FLOOR, 1.0))
                        else:
                            vol_scale = 1.0

                        slot_scale = min(1.0, len(selected) / float(top_k))
                        target_gross = slot_scale * vol_scale
                        if np.sum(w) > 1e-12:
                            w = w * (target_gross / np.sum(w))
                        w_new[selected] = w

            oneway_to = float(np.sum(np.abs(w_new - w_cur))) * 0.5
            w_cur = w_new
        else:
            oneway_to = 0.0

        gross = float(np.dot(w_cur, exec_ret[t + 1])) + (1.0 - float(np.sum(w_cur))) * LIQUID_DAILY_YIELD
        day_net = gross - oneway_to * (BASE_ONEWAY_BPS / 10000.0)
        all_hist_rets.append(day_net)

        if mask[t + 1]:
            net_rets.append(day_net)
            stress_rets.append(gross - oneway_to * (STRESS_ONEWAY_BPS / 10000.0))
            bench_rets.append(float(nifty_ret[t + 1]))
            turnovers.append(oneway_to)
            invested.append(float(np.sum(w_cur)))

    nr = np.array(net_rets)
    sr = np.array(stress_rets)
    br = np.array(bench_rets)
    to = np.array(turnovers)

    if len(nr) < 60:
        return {
            "net_sharpe": 0.0, "stress_sharpe": 0.0, "net_cagr": 0.0,
            "bench_cagr": 0.0, "excess_cagr": 0.0, "info_ratio": 0.0,
            "max_dd_pct": 100.0, "folds_passed": 0, "fold_sharpes": [],
            "annual_turnover": 0.0, "avg_invested_pct": 0.0,
        }

    eq = np.cumprod(1.0 + nr)
    peak = np.maximum.accumulate(eq)
    max_dd = abs(float(np.min(eq / peak - 1.0))) * 100.0
    net_cagr = _cagr(nr)
    bench_cagr = _cagr(br)

    chunks = np.array_split(nr, 5)
    fold_sharpes = [round(_sharpe(c), 2) for c in chunks]
    folds_passed = sum(1 for fs in fold_sharpes if fs > 0.0)

    return {
        "net_sharpe": round(_sharpe(nr), 3),
        "stress_sharpe": round(_sharpe(sr), 3),
        "net_cagr": round(net_cagr, 2),
        "bench_cagr": round(bench_cagr, 2),
        "excess_cagr": round(net_cagr - bench_cagr, 2),
        "info_ratio": round(_sharpe(nr - br), 3),
        "max_dd_pct": round(max_dd, 2),
        "folds_passed": int(folds_passed),
        "fold_sharpes": fold_sharpes,
        "annual_turnover": round(float(np.sum(to) / (len(nr) / 252.0)), 2),
        "avg_invested_pct": round(float(np.mean(invested) * 100.0), 1),
    }


def evaluate_panel_strategy(
    score_fn,
    full_panel: dict,
    split: str = "discovery",
    top_k: int = 10,
    rebalance_days: int = 5,
    use_regime_gate: bool = True,
) -> dict:
    top_k = int(np.clip(top_k, 5, 15))
    rebalance_days = int(np.clip(rebalance_days, 3, 20))

    if split == "discovery":
        eval_panel = slice_panel_dates(full_panel, "2020-01-01", DISCOVERY_END)
        mask = eval_panel["close"].index >= pd.Timestamp(DISCOVERY_START)
    else:
        eval_panel = full_panel
        mask = eval_panel["close"].index >= pd.Timestamp(OOS_START)

    scores = score_fn({k: v.copy() for k, v in eval_panel.items()}).astype(np.float64).values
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

    offsets = sorted(set(np.linspace(0, rebalance_days - 1, min(rebalance_days, 5), dtype=int)))

    # Multi-offset median for OOS (permanently blocks lucky single-offset OOS passes)
    if split == "oos":
        runs = [
            _simulate_offset(
                scores, vol_20, exec_px, exec_ret, nifty_ret, gate, mask,
                top_k, rebalance_days, use_regime_gate, offset=int(off),
            )
            for off in offsets
        ]
        return {
            "net_sharpe": round(float(np.median([r["net_sharpe"] for r in runs])), 3),
            "stress_sharpe": round(float(np.median([r["stress_sharpe"] for r in runs])), 3),
            "worst_offset_stress_sharpe": round(float(min(r["stress_sharpe"] for r in runs)), 3),
            "net_cagr": round(float(np.median([r["net_cagr"] for r in runs])), 2),
            "bench_cagr": runs[0]["bench_cagr"],
            "excess_cagr": round(float(np.median([r["excess_cagr"] for r in runs])), 2),
            "info_ratio": round(float(np.median([r["info_ratio"] for r in runs])), 3),
            "max_dd_pct": round(float(max(r["max_dd_pct"] for r in runs)), 2),
            "annual_turnover": round(float(np.median([r["annual_turnover"] for r in runs])), 2),
        }

    stats = _simulate_offset(
        scores, vol_20, exec_px, exec_ret, nifty_ret, gate, mask,
        top_k, rebalance_days, use_regime_gate, offset=0,
    )

    reasons = []
    if stats["net_sharpe"] < KILL_GATES["min_net_sharpe"]:
        reasons.append(f"Sh {stats['net_sharpe']} < {KILL_GATES['min_net_sharpe']}")
    if stats["stress_sharpe"] < KILL_GATES["min_stress_sharpe"]:
        reasons.append(f"StrSh {stats['stress_sharpe']} < {KILL_GATES['min_stress_sharpe']}")
    if stats["excess_cagr"] < KILL_GATES["min_excess_cagr"]:
        reasons.append(f"ExcessCAGR {stats['excess_cagr']}% < {KILL_GATES['min_excess_cagr']}%")
    if stats["info_ratio"] < KILL_GATES["min_info_ratio"]:
        reasons.append(f"IR {stats['info_ratio']} < {KILL_GATES['min_info_ratio']}")
    if stats["max_dd_pct"] > KILL_GATES["max_dd_pct"]:
        reasons.append(f"DD {stats['max_dd_pct']}% > {KILL_GATES['max_dd_pct']}%")
    if stats["folds_passed"] < KILL_GATES["min_folds_passed"]:
        reasons.append(f"Folds {stats['folds_passed']}/5 < {KILL_GATES['min_folds_passed']}")
    if stats["annual_turnover"] > KILL_GATES["max_annual_turnover"]:
        reasons.append(f"TO {stats['annual_turnover']}x > {KILL_GATES['max_annual_turnover']}x")

    if not reasons:
        off_sharpes = [stats["stress_sharpe"]]
        for off in offsets:
            if off == 0:
                continue
            ost = _simulate_offset(
                scores, vol_20, exec_px, exec_ret, nifty_ret, gate, mask,
                top_k, rebalance_days, use_regime_gate, offset=int(off),
            )
            off_sharpes.append(ost["stress_sharpe"])
        worst_off = round(min(off_sharpes), 3)
        stats["worst_offset_stress_sharpe"] = worst_off
        if worst_off < KILL_GATES["min_worst_offset_sharpe"]:
            reasons.append(f"WorstOffsetStrSh {worst_off} < {KILL_GATES['min_worst_offset_sharpe']}")

    stats["passed"] = len(reasons) == 0
    stats["fail_reasons"] = reasons
    return stats
