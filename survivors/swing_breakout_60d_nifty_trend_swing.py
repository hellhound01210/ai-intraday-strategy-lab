# Mode: swing | Name: breakout_60d_nifty_trend_swing
# Hypothesis: Institutional breakout strategy targeting stocks breaking 60-day highs while supported by a broad Nifty uptrend and high relative volume, avoiding excessive drawdown through tight structural filtering and strict parameter constraints.
# SL_ATR: 1.5 | TP_ATR: 4.5
# Discovery: {'total_trades': 365, 'trades_per_year': 104.3, 'avg_hold': 6.3, 'net_pf': 1.427, 'stress_pf': 1.345, 'max_dd_pct': 10.75, 'folds_passed': 4, 'net_return_pct': 55.47, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'total_trades': 133, 'trades_per_year': 88.7, 'avg_hold': 8.1, 'net_pf': 1.154, 'stress_pf': 1.067, 'max_dd_pct': 8.6, 'folds_passed': 3, 'net_return_pct': 4.67}

import numpy as np
import pandas as pd

def generate_signals(df):
    p1 = 2.5
    p2 = 0.01
    p3 = 585
    
    breakout_60 = df['close'] > df['high_60d']
    trend_ok = (df['above_20d_sma'] == 1) & (df['above_50d_sma'] == 1)
    nifty_trend = df['nifty_close'] > df['daily_sma20']
    vol_ok = df['tod_rvol'] >= p1
    gap_ok = df['gap_pct'] >= p2
    time_ok = df['bar_min'] >= p3
    vwap_ok = df['close'] > df['vwap']
    
    entry = breakout_60 & trend_ok & nifty_trend & vol_ok & gap_ok & time_ok & vwap_ok
    signals = np.where(entry, 1, 0)
    return signals
