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

KILL_GATES = {
    "min_net_sharpe": 1.25,
    "min_stress_sharpe": 1.00,
    "min_net_cagr": 15.0,
    "max_dd_pct": 22.0,
    "min_folds_passed": 4,   # Out of 5 chronological folds
    "max_annual_turnover": 40.0,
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
    """Compresses 5m bars to daily rows while preserving realistic 09:30 IST execution fills."""
    dates = df5m.index.normalize()
    mins = df5m.index.hour * 60 + df5m.index.minute

    daily = df5m.groupby(dates).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )

    # First bar at or after 09:30 IST (avoids opening-auction fantasy fills)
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

    if nifty_daily is not None:
        nifty_close = nifty_daily.reindex(idx).ffill()
    else:
        nifty_close = close.mean(axis=1)

    nifty_sma50 = nifty_close.rolling(50, min_periods=20).mean()
    nifty_sma200 = nifty_close.rolling(200, min_periods=60).mean()
    nifty_above_50d = (nifty_close > nifty_sma50).astype(np.float64)
    nifty_above_200d = (nifty_close > nifty_sma200).astype(np.float64)
    nifty_3d_gate = (nifty_above_200d.rolling(3, min_periods=1).min() == 1.0).astype(np.float64)

    return {
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "exec_0930": exec_0930,
        "ret_1d": ret_1d,
        "ret_3d": close.pct_change(3),
        "ret_5d": close.pct_change(5),
        "ret_20d": close.pct_change(20),
        "ret_60d": close.pct_change(60),
        "overnight_ret": overnight_ret,
        "intraday_ret": intraday_ret,
        "vol_20d": vol_20d,
        "vol_60d": vol_60d,
        "rvol_20d": rvol_20d,
        "dist_high_60d": dist_high_60d,
        "nifty_close": nifty_close,
        "nifty_above_50d": nifty_above_50d,
        "nifty_above_200d": nifty_above_200d,
        "nifty_3d_gate": nifty_3d_gate,
    }


def slice_panel_dates(panel: dict, start: str, end: str | None = None) -> dict:
    if end is None:
        return {k: v.loc[start:].copy() for k, v in panel.items()}
    return {k: v.loc[start:end].copy() for k, v in panel.items()}


def _compute_metrics(net_ret: np.ndarray, stress_ret: np.ndarray, turnover_arr: np.ndarray) -> dict:
    n = len(net_ret)
    if n < 60:
        return {
            "net_sharpe": 0.0, "stress_sharpe": 0.0, "net_cagr": 0.0,
            "max_dd_pct": 100.0, "folds_passed": 0, "fold_sharpes": [],
            "annual_turnover": 0.0, "avg_invested_pct": 0.0,
        }

    def _sharpe(r: np.ndarray) -> float:
        s = np.std(r)
        return float(np.mean(r) / s * np.sqrt(252.0)) if s > 1e-12 else 0.0

    eq = np.cumprod(1.0 + net_ret)
    years = n / 252.0
    cagr = (eq[-1] ** (1.0 / max(years, 0.25)) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq)
    max_dd = abs(float(np.min(eq / peak - 1.0))) * 100.0

    chunks = np.array_split(net_ret, 5)
    fold_sharpes = [round(_sharpe(c), 2) for c in chunks]
    folds_passed = sum(1 for fs in fold_sharpes if fs > 0.0)

    return {
        "net_sharpe": round(_sharpe(net_ret), 3),
        "stress_sharpe": round(_sharpe(stress_ret), 3),
        "net_cagr": round(float(cagr), 2),
        "max_dd_pct": round(max_dd, 2),
        "folds_passed": int(folds_passed),
        "fold_sharpes": fold_sharpes,
        "annual_turnover": round(float(np.sum(turnover_arr) / max(years, 0.25)), 2),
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

    # Compute scores on full history strictly up to split end to warm up 60d/200d rolling windows
    if split == "discovery":
        eval_panel = slice_panel_dates(full_panel, "2020-01-01", DISCOVERY_END)
        mask = eval_panel["close"].index >= pd.Timestamp(DISCOVERY_START)
    else:
        eval_panel = full_panel
        mask = eval_panel["close"].index >= pd.Timestamp(OOS_START)

    scores_df = score_fn({k: v.copy() for k, v in eval_panel.items()})
    scores = scores_df.astype(np.float64).values
    vol_20 = eval_panel["vol_20d"].values
    exec_px = eval_panel["exec_0930"].values
    gate = eval_panel["nifty_3d_gate"].values

    # Execution-to-execution daily return: exec_0930[t+1] -> exec_0930[t+2]
    exec_ret = np.zeros_like(exec_px)
    valid_px = (exec_px[:-1] > 0) & np.isfinite(exec_px[:-1]) & np.isfinite(exec_px[1:])
    exec_ret[:-1] = np.where(valid_px, (exec_px[1:] / exec_px[:-1]) - 1.0, 0.0)
    exec_ret = np.clip(exec_ret, -0.25, 0.25)

    n_days, n_syms = scores.shape
    w_cur = np.zeros(n_syms, dtype=np.float64)
    net_rets, stress_rets, turnovers, invested = [], [], [], []

    days_since_reb = rebalance_days
    for t in range(n_days - 2):
        # Rebalance decision made after day t close -> executed at day t+1 09:30 IST
        if days_since_reb >= rebalance_days or (use_regime_gate and gate[t] == 0.0 and w_cur.sum() > 0):
            days_since_reb = 0
            w_new = np.zeros(n_syms, dtype=np.float64)
            if (not use_regime_gate) or (gate[t] == 1.0):
                sc = scores[t]
                v = vol_20[t]
                eligible = np.where(np.isfinite(sc) & (sc > 0.0) & np.isfinite(v) & (v > 0.05) & np.isfinite(exec_px[t + 1]))[0]
                if len(eligible) > 0:
                    order = eligible[np.argsort(sc[eligible])[::-1][:top_k]]
                    inv_v = 1.0 / v[order]
                    w = inv_v / np.sum(inv_v)
                    w = np.minimum(w, MAX_SINGLE_WEIGHT)
                    # Scale down proportionally if fewer than top_k eligible
                    scale = min(1.0, len(order) / float(top_k))
                    w = w * (scale / max(np.sum(w), 1e-12)) * scale if np.sum(w) > scale else w
                    w_new[order] = w

            oneway_to = float(np.sum(np.abs(w_new - w_cur))) * 0.5
            w_cur = w_new
        else:
            oneway_to = 0.0
        days_since_reb += 1

        # Portfolio return earned from exec_0930[t+1] to exec_0930[t+2]
        gross = float(np.dot(w_cur, exec_ret[t + 1])) + (1.0 - float(np.sum(w_cur))) * LIQUID_DAILY_YIELD
        if mask[t + 1]:
            net_rets.append(gross - oneway_to * (BASE_ONEWAY_BPS / 10000.0))
            stress_rets.append(gross - oneway_to * (STRESS_ONEWAY_BPS / 10000.0))
            turnovers.append(oneway_to)
            invested.append(float(np.sum(w_cur)))

    stats = _compute_metrics(np.array(net_rets), np.array(stress_rets), np.array(turnovers))
    stats["avg_invested_pct"] = round(float(np.mean(invested) * 100.0), 1) if invested else 0.0

    if split == "discovery":
        reasons = []
        if stats["net_sharpe"] < KILL_GATES["min_net_sharpe"]:
            reasons.append(f"Sharpe {stats['net_sharpe']} < {KILL_GATES['min_net_sharpe']}")
        if stats["stress_sharpe"] < KILL_GATES["min_stress_sharpe"]:
            reasons.append(f"StressSharpe {stats['stress_sharpe']} < {KILL_GATES['min_stress_sharpe']}")
        if stats["net_cagr"] < KILL_GATES["min_net_cagr"]:
            reasons.append(f"CAGR {stats['net_cagr']}% < {KILL_GATES['min_net_cagr']}%")
        if stats["max_dd_pct"] > KILL_GATES["max_dd_pct"]:
            reasons.append(f"MaxDD {stats['max_dd_pct']}% > {KILL_GATES['max_dd_pct']}%")
        if stats["folds_passed"] < KILL_GATES["min_folds_passed"]:
            reasons.append(f"Folds {stats['folds_passed']}/5 < {KILL_GATES['min_folds_passed']}")
        if stats["annual_turnover"] > KILL_GATES["max_annual_turnover"]:
            reasons.append(f"Turnover {stats['annual_turnover']}x > {KILL_GATES['max_annual_turnover']}x")

        stats["passed"] = len(reasons) == 0
        stats["fail_reasons"] = reasons

    return stats
