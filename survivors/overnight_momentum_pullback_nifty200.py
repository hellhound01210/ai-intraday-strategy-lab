# Name: overnight_momentum_pullback_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Institutional accumulation is often masked by intraday retail noise, visible primarily in cumulative overnight returns. By selecting stocks with robust positive overnight returns combined with a healthy short-term pullback (negative 3d return) within a broader 60-day uptrend, and adjusting for 20-day volatility, we capture high-conviction continuation entries with lower turnover and reduced slippage.
# Discovery: {'net_sharpe': 1.923, 'stress_sharpe': 1.808, 'net_cagr': 32.14, 'max_dd_pct': 10.94, 'folds_passed': 5, 'fold_sharpes': [1.76, 0.84, 0.65, 2.41, 3.68], 'annual_turnover': 16.63, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.168, 'stress_sharpe': 0.047, 'net_cagr': 1.24, 'max_dd_pct': 11.52, 'folds_passed': 3, 'fold_sharpes': [-0.35, 0.25, 1.56, -0.8, 0.3], 'annual_turnover': 13.07, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    overnight_ret = panel['overnight_ret']
    ret_3d = panel['ret_3d']
    ret_60d = panel['ret_60d']
    vol_20d = panel['vol_20d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters
    p_overnight_window = 10
    p_pullback_weight = 1.0
    p_trend_weight = 0.5
    p_vol_lookback = 20

    # Cumulative overnight momentum over recent rebalance window
    cum_overnight = overnight_ret.rolling(window=p_overnight_window).sum()
    
    # Risk-adjusted components
    risk_adj_overnight = cum_overnight.div(vol_20d.replace(0, np.nan))
    risk_adj_trend = ret_60d.div(vol_20d.replace(0, np.nan))
    
    # Pullback signal: negative 3d return (buying the dip in uptrend)
    pullback_score = (-ret_3d).div(vol_20d.replace(0, np.nan))

    # Composite score: reward overnight accumulation + pullback + medium-term trend
    score = (
        risk_adj_overnight.rank(axis=1, pct=True) * 1.5 +
        pullback_score.rank(axis=1, pct=True) * p_pullback_weight +
        risk_adj_trend.rank(axis=1, pct=True) * p_trend_weight
    )

    # Regime gate application
    if nifty_gate is not None:
        gate_matrix = pd.DataFrame(np.outer(nifty_gate.values, np.ones(close.shape[1])), index=close.index, columns=close.columns)
        score = score.where(gate_matrix > 0, 0.0)

    return score.fillna(0.0)
