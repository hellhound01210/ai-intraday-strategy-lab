from pathlib import Path
import numpy as np
import pandas as pd

DISCOVERY_START = "2021-01-01"
DISCOVERY_END = "2024-06-30"
OOS_START = "2024-07-01"

BASE_COST_BPS = 15.3      # NSE MIS statutory + realistic slippage
STRESS_COST_BPS = 25.0    # Stress test cost
MAX_TRADES_PER_DAY = 2
CAPITAL_PER_TRADE = 0.20  # 20% notional per slot

KILL_GATES = {
    "min_net_pf": 1.15,
    "min_stress_pf": 1.05,
    "min_folds_passed": 4,       # Out of 5 chronological folds
    "min_trades_per_year": 150,
    "max_trades_per_year": 2500,
    "max_dd_pct": 20.0,
}


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    dt_col = None
    for cand in ("datetime", "timestamp", "date", "time"):
        if cand in df.columns:
            dt_col = cand
            break

    if dt_col is not None:
        idx = pd.to_datetime(df[dt_col])
        df = df.drop(columns=[dt_col])
        df.index = idx
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)

    required = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    df = df[required].astype(np.float64).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_universe(data_dir: str, max_symbols: int = 200) -> dict[str, pd.DataFrame]:
    root = Path(data_dir)
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    nifty_df = None
    raw = {}
    for fp in files:
        sym = fp.stem.upper()
        df = _normalize_df(pd.read_parquet(fp))
        if len(df) < 5000:
            continue
        if "NIFTYBEES" in sym:
            nifty_df = df[["close"]].rename(columns={"close": "nifty_close"})
        else:
            raw[sym] = df
        if len(raw) >= max_symbols and nifty_df is not None:
            break

    universe = {}
    for sym, df in raw.items():
        if nifty_df is not None:
            df = df.join(nifty_df, how="left")
            df["nifty_close"] = df["nifty_close"].ffill()
        else:
            df["nifty_close"] = np.nan
        universe[sym] = df

    return universe


def _compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr).rolling(period, min_periods=5).mean().bfill().values


def _simulate_symbol(
    df: pd.DataFrame, signals: np.ndarray, sl_atr: float = 1.5, tp_atr: float = 3.0
) -> list[tuple[pd.Timestamp, float, int]]:
    """Entry-trigger simulator with ATR SL/TP, pessimistic SL-first ordering, and 15:15 square-off."""
    n = len(df)
    if n < 20:
        return []

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atr = _compute_atr(df, 14)
    dates = df.index.normalize().values
    minutes = (df.index.hour * 60 + df.index.minute).values

    trades = []
    pos = 0
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_bar = 0
    cur_day = dates[0]
    day_trades = 0

    for i in range(n - 1):
        if dates[i] != cur_day:
            cur_day = dates[i]
            day_trades = 0

        # Check intrabar SL/TP (pessimistic: SL checked before TP)
        if pos != 0:
            if pos == 1:
                if lows[i] <= sl_price:
                    exit_px = min(opens[i], sl_price)
                    trades.append((dates[i], float((exit_px - entry_price) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
                if highs[i] >= tp_price:
                    exit_px = max(opens[i], tp_price)
                    trades.append((dates[i], float((exit_px - entry_price) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
            else:
                if highs[i] >= sl_price:
                    exit_px = max(opens[i], sl_price)
                    trades.append((dates[i], float((entry_price - exit_px) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
                if lows[i] <= tp_price:
                    exit_px = min(opens[i], tp_price)
                    trades.append((dates[i], float((entry_price - exit_px) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue

        next_same_day = dates[i + 1] == dates[i]
        is_eod_bar = (minutes[i] >= 15 * 60 + 15) or (not next_same_day)

        # Mandatory 15:15 IST square-off
        if pos != 0 and is_eod_bar:
            gross = (closes[i] - entry_price) / entry_price * pos
            trades.append((dates[i], float(gross), i - entry_bar + 1))
            pos = 0
            continue

        sig = int(signals[i])
        next_min = minutes[i + 1]

        # Exit only on explicit opposite signal (not when sig == 0)
        if pos != 0 and sig == -pos and next_same_day:
            gross = (opens[i + 1] - entry_price) / entry_price * pos
            trades.append((dates[i + 1], float(gross), i - entry_bar + 1))
            pos = 0

        # Entry at next bar open (09:20 to 14:45 IST)
        if pos == 0 and sig in (-1, 1) and next_same_day:
            if (9 * 60 + 20) <= next_min <= (14 * 60 + 45) and day_trades < MAX_TRADES_PER_DAY:
                entry_price = opens[i + 1]
                cur_atr = atr[i]
                if entry_price > 0 and cur_atr > 0:
                    pos = sig
                    entry_bar = i + 1
                    sl_price = entry_price - pos * sl_atr * cur_atr
                    tp_price = entry_price + pos * tp_atr * cur_atr
                    day_trades += 1

    return trades


def _compute_stats(trades: list[tuple[pd.Timestamp, float, int]], years: float) -> dict:
    if not trades:
        return {
            "total_trades": 0, "trades_per_year": 0.0, "avg_hold_bars": 0.0,
            "net_pf": 0.0, "stress_pf": 0.0,
            "max_dd_pct": 100.0, "folds_passed": 0, "net_return_pct": 0.0,
        }

    tdf = pd.DataFrame(trades, columns=["date", "gross", "hold_bars"]).sort_values("date")
    tdf["net"] = tdf["gross"] - (BASE_COST_BPS / 10000.0)
    tdf["stress"] = tdf["gross"] - (STRESS_COST_BPS / 10000.0)

    def _pf(series: pd.Series) -> float:
        wins = series[series > 0].sum()
        losses = abs(series[series < 0].sum())
        if losses == 0:
            return 9.99 if wins > 0 else 0.0
        return float(wins / losses)

    chunks = np.array_split(tdf["net"].values, 5)
    folds_passed = sum(1 for c in chunks if len(c) > 0 and _pf(pd.Series(c)) > 1.0)

    daily_ret = tdf.groupby("date")["net"].sum() * CAPITAL_PER_TRADE
    equity = (1.0 + daily_ret).cumprod()
    peak = equity.cummax()
    dd = (equity / peak - 1.0).min()

    return {
        "total_trades": int(len(tdf)),
        "trades_per_year": round(len(tdf) / max(years, 0.25), 1),
        "avg_hold_bars": round(float(tdf["hold_bars"].mean()), 1),
        "net_pf": round(_pf(tdf["net"]), 3),
        "stress_pf": round(_pf(tdf["stress"]), 3),
        "max_dd_pct": round(abs(float(dd)) * 100.0, 2),
        "folds_passed": int(folds_passed),
        "net_return_pct": round((float(equity.iloc[-1]) - 1.0) * 100.0, 2),
    }


def evaluate_strategy(
    signal_fn,
    universe: dict[str, pd.DataFrame],
    split: str = "discovery",
    sl_atr: float = 1.5,
    tp_atr: float = 3.0,
) -> dict:
    sl_atr = float(np.clip(sl_atr, 1.0, 3.0))
    tp_atr = float(np.clip(tp_atr, 1.5, 6.0))

    all_trades = []
    for sym, full_df in universe.items():
        df = full_df.loc[DISCOVERY_START:DISCOVERY_END] if split == "discovery" else full_df.loc[OOS_START:]
        if len(df) < 500:
            continue
        sig = pd.Series(signal_fn(df.copy()), index=df.index).fillna(0).astype(np.int8).values
        all_trades.extend(_simulate_symbol(df, sig, sl_atr=sl_atr, tp_atr=tp_atr))

    years = 3.5 if split == "discovery" else 1.5
    stats = _compute_stats(all_trades, years)

    if split == "discovery":
        reasons = []
        if stats["net_pf"] < KILL_GATES["min_net_pf"]:
            reasons.append(f"PF {stats['net_pf']} < {KILL_GATES['min_net_pf']}")
        if stats["stress_pf"] < KILL_GATES["min_stress_pf"]:
            reasons.append(f"StressPF {stats['stress_pf']} < {KILL_GATES['min_stress_pf']}")
        if stats["folds_passed"] < KILL_GATES["min_folds_passed"]:
            reasons.append(f"Folds {stats['folds_passed']}/5 < {KILL_GATES['min_folds_passed']}")
        if stats["trades_per_year"] < KILL_GATES["min_trades_per_year"]:
            reasons.append(f"Trades/yr {stats['trades_per_year']} < {KILL_GATES['min_trades_per_year']}")
        if stats["trades_per_year"] > KILL_GATES["max_trades_per_year"]:
            reasons.append(f"Trades/yr {stats['trades_per_year']} > {KILL_GATES['max_trades_per_year']}")
        if stats["max_dd_pct"] > KILL_GATES["max_dd_pct"]:
            reasons.append(f"MaxDD {stats['max_dd_pct']}% > {KILL_GATES['max_dd_pct']}%")

        stats["passed"] = len(reasons) == 0
        stats["fail_reasons"] = reasons

    return stats
