from pathlib import Path
import numpy as np
import pandas as pd

DISCOVERY_START = "2021-01-01"
DISCOVERY_END = "2024-06-30"
OOS_START = "2024-07-01"

MODE_CFG = {
    "intraday": {
        "base_cost_bps": 15.3,
        "stress_cost_bps": 25.0,
        "capital_per_trade": 0.20,
        "min_trades_per_year": 100,
        "max_trades_per_year": 2500,
        "max_dd_pct": 20.0,
    },
    "swing": {
        "base_cost_bps": 40.0,     # NSE CNC delivery + slippage
        "stress_cost_bps": 60.0,
        "capital_per_trade": 0.10, # 10% notional per swing slot
        "min_trades_per_year": 60,
        "max_trades_per_year": 1200,
        "max_dd_pct": 25.0,
    },
}

KILL_GATES = {
    "min_net_pf": 1.15,
    "min_stress_pf": 1.05,
    "min_folds_passed": 4,  # Out of 5 chronological folds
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


def _add_structure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds strictly causal multi-day structure, S/R levels, VWAP, OR, and TOD-RVOL."""
    dates = df.index.normalize()
    minutes = df.index.hour * 60 + df.index.minute
    df["bar_min"] = minutes

    # Daily OHLC strictly shifted by 1 completed trading day (zero lookahead)
    daily = df.groupby(dates).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
    )
    prev_c = daily["d_close"].shift(1)
    daily["pdc"] = prev_c
    daily["pdh"] = daily["d_high"].shift(1)
    daily["pdl"] = daily["d_low"].shift(1)
    daily["high_20d"] = daily["d_high"].rolling(20, min_periods=10).max().shift(1)
    daily["low_20d"] = daily["d_low"].rolling(20, min_periods=10).min().shift(1)
    daily["high_60d"] = daily["d_high"].rolling(60, min_periods=20).max().shift(1)
    daily["daily_sma20"] = daily["d_close"].rolling(20, min_periods=10).mean().shift(1)
    daily["daily_sma50"] = daily["d_close"].rolling(50, min_periods=20).mean().shift(1)

    tr_d = pd.concat(
        [
            daily["d_high"] - daily["d_low"],
            (daily["d_high"] - prev_c).abs(),
            (daily["d_low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily["daily_atr14"] = tr_d.rolling(14, min_periods=5).mean().shift(1)

    for col in ("pdc", "pdh", "pdl", "high_20d", "low_20d", "high_60d", "daily_sma20", "daily_sma50", "daily_atr14"):
        df[col] = dates.map(daily[col])

    df["above_20d_sma"] = (df["pdc"] > df["daily_sma20"]).astype(np.int8)
    df["above_50d_sma"] = (df["pdc"] > df["daily_sma50"]).astype(np.int8)

    # Causal intraday day-open & overnight gap
    day_open_today = dates.map(daily["d_open"])
    df["gap_pct"] = (day_open_today - df["pdc"]) / df["pdc"]

    # Causal intraday VWAP
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_pv = (tp * df["volume"]).groupby(dates).cumsum()
    cum_v = df["volume"].groupby(dates).cumsum().replace(0, np.nan)
    df["vwap"] = cum_pv / cum_v

    # Causal 15-minute Opening Range (09:15-09:30)
    is_or = minutes < (9 * 60 + 30)
    df["or_high"] = df["high"].where(is_or).groupby(dates).cummax().groupby(dates).ffill()
    df["or_low"] = df["low"].where(is_or).groupby(dates).cummin().groupby(dates).ffill()

    # Causal Time-of-Day Relative Volume (past 20 days at same 5m slot)
    slot_avg_vol = df.groupby(minutes)["volume"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    df["tod_rvol"] = (df["volume"] / slot_avg_vol.replace(0, np.nan)).clip(upper=50.0)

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
        universe[sym] = _add_structure_features(df)

    return universe


def _compute_5m_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr).rolling(period, min_periods=5).mean().bfill().values


def _simulate_intraday(
    df: pd.DataFrame, signals: np.ndarray, sl_atr: float = 1.5, tp_atr: float = 3.0
) -> list[tuple[pd.Timestamp, float, int]]:
    n = len(df)
    if n < 20:
        return []

    opens, highs, lows, closes = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    atr = _compute_5m_atr(df, 14)
    dates = df.index.normalize().values
    minutes = df["bar_min"].values

    trades = []
    pos, entry_price, sl_price, tp_price, entry_bar = 0, 0.0, 0.0, 0.0, 0
    cur_day = dates[0]
    day_trades = 0

    for i in range(n - 1):
        if dates[i] != cur_day:
            cur_day = dates[i]
            day_trades = 0

        if pos != 0:
            if pos == 1:
                if lows[i] <= sl_price:
                    px = min(opens[i], sl_price)
                    trades.append((dates[i], float((px - entry_price) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
                if highs[i] >= tp_price:
                    px = max(opens[i], tp_price)
                    trades.append((dates[i], float((px - entry_price) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
            else:
                if highs[i] >= sl_price:
                    px = max(opens[i], sl_price)
                    trades.append((dates[i], float((entry_price - px) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue
                if lows[i] <= tp_price:
                    px = min(opens[i], tp_price)
                    trades.append((dates[i], float((entry_price - px) / entry_price), i - entry_bar + 1))
                    pos = 0
                    continue

        next_same_day = dates[i + 1] == dates[i]
        is_eod = (minutes[i] >= 15 * 60 + 15) or (not next_same_day)

        if pos != 0 and is_eod:
            trades.append((dates[i], float((closes[i] - entry_price) / entry_price * pos), i - entry_bar + 1))
            pos = 0
            continue

        sig = int(signals[i])
        if pos != 0 and sig == -pos and next_same_day:
            trades.append((dates[i + 1], float((opens[i + 1] - entry_price) / entry_price * pos), i - entry_bar + 1))
            pos = 0

        if pos == 0 and sig in (-1, 1) and next_same_day:
            if (9 * 60 + 20) <= minutes[i + 1] <= (14 * 60 + 45) and day_trades < 2:
                entry_price = opens[i + 1]
                cur_atr = atr[i]
                if entry_price > 0 and cur_atr > 0:
                    pos = sig
                    entry_bar = i + 1
                    sl_price = entry_price - pos * sl_atr * cur_atr
                    tp_price = entry_price + pos * tp_atr * cur_atr
                    day_trades += 1

    return trades


def _simulate_swing(
    df: pd.DataFrame, signals: np.ndarray, sl_atr: float = 1.5, tp_atr: float = 3.0, max_hold_days: int = 10
) -> list[tuple[pd.Timestamp, float, int]]:
    """Long-only NSE CNC delivery simulator using daily_atr14 SL/TP and multi-day holding."""
    n = len(df)
    if n < 20:
        return []

    opens, highs, lows, closes = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    d_atr = df["daily_atr14"].values
    dates = df.index.normalize().values
    minutes = df["bar_min"].values

    # Trading-day counter for max_hold_days
    day_num = np.zeros(n, dtype=np.int32)
    for i in range(1, n):
        day_num[i] = day_num[i - 1] + (1 if dates[i] != dates[i - 1] else 0)

    trades = []
    pos, entry_price, sl_price, tp_price, entry_day = 0, 0.0, 0.0, 0.0, 0

    for i in range(n - 1):
        if pos == 1:
            if lows[i] <= sl_price:
                px = min(opens[i], sl_price)  # Realistic overnight gap-down fill
                trades.append((dates[i], float((px - entry_price) / entry_price), int(day_num[i] - entry_day + 1)))
                pos = 0
                continue
            if highs[i] >= tp_price:
                px = max(opens[i], tp_price)
                trades.append((dates[i], float((px - entry_price) / entry_price), int(day_num[i] - entry_day + 1)))
                pos = 0
                continue

            is_eod = (minutes[i] >= 15 * 60 + 15) or (dates[i + 1] != dates[i])
            if is_eod and (day_num[i] - entry_day) >= max_hold_days:
                trades.append((dates[i], float((closes[i] - entry_price) / entry_price), int(day_num[i] - entry_day + 1)))
                pos = 0
                continue

        sig = int(signals[i])
        if pos == 1 and sig == -1:
            trades.append((dates[i + 1], float((opens[i + 1] - entry_price) / entry_price), int(day_num[i + 1] - entry_day + 1)))
            pos = 0
            continue

        if pos == 0 and sig == 1:
            entry_price = opens[i + 1]
            cur_atr = d_atr[i]
            if entry_price > 0 and np.isfinite(cur_atr) and cur_atr > 0:
                pos = 1
                entry_day = day_num[i + 1]
                sl_price = entry_price - sl_atr * cur_atr
                tp_price = entry_price + tp_atr * cur_atr

    return trades


def _compute_stats(trades: list[tuple[pd.Timestamp, float, int]], years: float, mode: str) -> dict:
    cfg = MODE_CFG[mode]
    if not trades:
        return {
            "total_trades": 0, "trades_per_year": 0.0, "avg_hold": 0.0,
            "net_pf": 0.0, "stress_pf": 0.0,
            "max_dd_pct": 100.0, "folds_passed": 0, "net_return_pct": 0.0,
        }

    tdf = pd.DataFrame(trades, columns=["date", "gross", "hold"]).sort_values("date")
    tdf["net"] = tdf["gross"] - (cfg["base_cost_bps"] / 10000.0)
    tdf["stress"] = tdf["gross"] - (cfg["stress_cost_bps"] / 10000.0)

    def _pf(series: pd.Series) -> float:
        wins = series[series > 0].sum()
        losses = abs(series[series < 0].sum())
        if losses == 0:
            return 9.99 if wins > 0 else 0.0
        return float(wins / losses)

    chunks = np.array_split(tdf["net"].values, 5)
    folds_passed = sum(1 for c in chunks if len(c) > 0 and _pf(pd.Series(c)) > 1.0)

    daily_ret = tdf.groupby("date")["net"].sum() * cfg["capital_per_trade"]
    equity = (1.0 + daily_ret).cumprod()
    peak = equity.cummax()
    dd = (equity / peak - 1.0).min()

    return {
        "total_trades": int(len(tdf)),
        "trades_per_year": round(len(tdf) / max(years, 0.25), 1),
        "avg_hold": round(float(tdf["hold"].mean()), 1),
        "net_pf": round(_pf(tdf["net"]), 3),
        "stress_pf": round(_pf(tdf["stress"]), 3),
        "max_dd_pct": round(abs(float(dd)) * 100.0, 2),
        "folds_passed": int(folds_passed),
        "net_return_pct": round((float(equity.iloc[-1]) - 1.0) * 100.0, 2),
    }


def evaluate_strategy(
    signal_fn,
    universe: dict[str, pd.DataFrame],
    mode: str = "swing",
    split: str = "discovery",
    sl_atr: float = 1.5,
    tp_atr: float = 3.0,
) -> dict:
    sl_atr = float(np.clip(sl_atr, 1.0, 3.0))
    tp_atr = float(np.clip(tp_atr, 1.5, 6.0))
    cfg = MODE_CFG[mode]

    all_trades = []
    for sym, full_df in universe.items():
        df = full_df.loc[DISCOVERY_START:DISCOVERY_END] if split == "discovery" else full_df.loc[OOS_START:]
        if len(df) < 500:
            continue
        sig = pd.Series(signal_fn(df.copy()), index=df.index).fillna(0).astype(np.int8).values
        if mode == "swing":
            all_trades.extend(_simulate_swing(df, sig, sl_atr=sl_atr, tp_atr=tp_atr))
        else:
            all_trades.extend(_simulate_intraday(df, sig, sl_atr=sl_atr, tp_atr=tp_atr))

    years = 3.5 if split == "discovery" else 1.5
    stats = _compute_stats(all_trades, years, mode)

    if split == "discovery":
        reasons = []
        if stats["net_pf"] < KILL_GATES["min_net_pf"]:
            reasons.append(f"PF {stats['net_pf']} < {KILL_GATES['min_net_pf']}")
        if stats["stress_pf"] < KILL_GATES["min_stress_pf"]:
            reasons.append(f"StressPF {stats['stress_pf']} < {KILL_GATES['min_stress_pf']}")
        if stats["folds_passed"] < KILL_GATES["min_folds_passed"]:
            reasons.append(f"Folds {stats['folds_passed']}/5 < {KILL_GATES['min_folds_passed']}")
        if stats["trades_per_year"] < cfg["min_trades_per_year"]:
            reasons.append(f"T/yr {stats['trades_per_year']} < {cfg['min_trades_per_year']}")
        if stats["trades_per_year"] > cfg["max_trades_per_year"]:
            reasons.append(f"T/yr {stats['trades_per_year']} > {cfg['max_trades_per_year']}")
        if stats["max_dd_pct"] > cfg["max_dd_pct"]:
            reasons.append(f"MaxDD {stats['max_dd_pct']}% > {cfg['max_dd_pct']}%")

        stats["passed"] = len(reasons) == 0
        stats["fail_reasons"] = reasons

    return stats
