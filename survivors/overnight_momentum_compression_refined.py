# Name: overnight_momentum_compression_refined | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Mutating overnight_momentum_compression by adding an intraday noise penalty and volume confirmation (rvol_20d) to filter out false institutional breakouts, enhancing consistency across weaker folds.
# Discovery: {'net_sharpe': 2.13, 'stress_sharpe': 2.063, 'net_cagr': 44.23, 'bench_cagr': 15.37, 'excess_cagr': 28.86, 'info_ratio': 1.138, 'max_dd_pct': 9.97, 'folds_passed': 5, 'fold_sharpes': [2.67, 1.23, 1.43, 3.66, 2.39], 'annual_turnover': 11.69, 'avg_invested_pct': 61.9, 'worst_offset_stress_sharpe': 1.264, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.726, 'stress_sharpe': 0.65, 'net_cagr': 9.38, 'bench_cagr': 4.13, 'excess_cagr': 5.25, 'info_ratio': 0.308, 'max_dd_pct': 10.15, 'folds_passed': 5, 'fold_sharpes': [0.8, 2.13, 0.18, 0.14, 1.56], 'annual_turnover': 10.5, 'avg_invested_pct': 50.1}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    overnight = panel['overnight_ret']
    intraday = panel['intraday_ret']
    ret_60d = panel['ret_60d']
    vol_ratio = panel['vol_20d'] / panel['vol_60d']
    rvol_20d = panel['rvol_20d']
    
    # 4 Free Parameters
    p_accum_w = 0.35
    p_comp_w = 0.25
    p_trend_w = 0.25
    p_rvol_w = 0.15
    
    # Institutional overnight accumulation score over 10 days, penalizing noisy intraday reversals
    net_flow = overnight - 0.3 * intraday
    accum = net_flow.rolling(10, min_periods=5).mean()
    
    # Volatility compression factor (lower ratio is better, so invert it)
    comp = 1.0 / (vol_ratio + 1e-8)
    
    # Multi-day trend filter
    trend = ret_60d
    
    # Relative volume confirmation
    rvol = rvol_20d
    
    # Cross-sectional ranks
    s_accum = accum.rank(axis=1, pct=True)
    s_comp = comp.rank(axis=1, pct=True)
    s_trend = trend.rank(axis=1, pct=True)
    s_rvol = rvol.rank(axis=1, pct=True)
    
    score = (s_accum * p_accum_w + 
             s_comp * p_comp_w + 
             s_trend * p_trend_w + 
             s_rvol * p_rvol_w)
    
    if 'nifty_3d_gate' in panel:
        gate = panel['nifty_3d_gate']
        score = score.multiply(gate, axis=0)
        
    return score
