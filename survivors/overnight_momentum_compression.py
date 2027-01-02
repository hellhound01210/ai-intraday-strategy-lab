# Name: overnight_momentum_compression | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Institutional accumulation leaves a footprint in persistent positive overnight returns combined with localized volatility compression before an explosive continuation.
# Discovery: {'net_sharpe': 2.03, 'stress_sharpe': 1.971, 'net_cagr': 42.9, 'bench_cagr': 15.37, 'excess_cagr': 27.53, 'info_ratio': 1.081, 'max_dd_pct': 10.02, 'folds_passed': 5, 'fold_sharpes': [2.36, 1.1, 1.4, 3.28, 2.56], 'annual_turnover': 10.71, 'avg_invested_pct': 61.5, 'worst_offset_stress_sharpe': 1.414, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.97, 'stress_sharpe': 0.893, 'net_cagr': 12.46, 'bench_cagr': 4.13, 'excess_cagr': 8.32, 'info_ratio': 0.478, 'max_dd_pct': 10.36, 'folds_passed': 5, 'fold_sharpes': [0.43, 2.55, 0.71, 0.67, 2.74], 'annual_turnover': 10.25, 'avg_invested_pct': 50.9}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    overnight = panel['overnight_ret']
    ret_60d = panel['ret_60d']
    vol_ratio = panel['vol_20d'] / panel['vol_60d']
    
    # Institutional overnight accumulation score over 10 days
    accum = overnight.rolling(10, min_periods=5).mean()
    
    # Volatility compression factor (lower ratio is better, so invert it)
    comp = 1.0 / (vol_ratio + 1e-8)
    
    # Multi-day trend filter
    trend = ret_60d
    
    # Cross-sectional ranks
    s_accum = accum.rank(axis=1, pct=True)
    s_comp = comp.rank(axis=1, pct=True)
    s_trend = trend.rank(axis=1, pct=True)
    
    score = s_accum * 0.4 + s_comp * 0.3 + s_trend * 0.3
    
    if 'nifty_3d_gate' in panel:
        gate = panel['nifty_3d_gate']
        score = score.multiply(gate, axis=0)
        
    return score
