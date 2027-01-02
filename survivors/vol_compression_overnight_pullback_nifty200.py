# Name: vol_compression_overnight_pullback_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Mutating the volatility compression pullback parent by integrating institutional overnight accumulation flow and relative volume expansion. By combining volatility compression (coiling), overnight return momentum (informed institutional buying), and short-term pullbacks in an uptrend, we capture high-quality entries with reduced drawdowns and robust multi-fold consistency.
# Discovery: {'net_sharpe': 1.99, 'stress_sharpe': 1.878, 'net_cagr': 34.54, 'max_dd_pct': 13.16, 'folds_passed': 5, 'fold_sharpes': [3.28, 1.78, 0.39, 3.51, 2.46], 'annual_turnover': 16.61, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.259, 'stress_sharpe': 0.144, 'net_cagr': 2.26, 'max_dd_pct': 9.7, 'folds_passed': 4, 'fold_sharpes': [0.43, 0.73, -0.68, 0.44, 1.06], 'annual_turnover': 12.61, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    vol_20d = panel['vol_20d']
    vol_60d = panel['vol_60d']
    ret_3d = panel['ret_3d']
    ret_60d = panel['ret_60d']
    rvol_20d = panel['rvol_20d']
    overnight_ret = panel['overnight_ret']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters (Max 4 free numerical parameters)
    p_compression_weight = 1.0
    p_overnight_weight = 1.2
    p_pullback_weight = 1.0
    p_rvol_weight = 0.5

    # 1. Volatility compression: low 20d vol relative to 60d vol
    vol_ratio = vol_20d.div(vol_60d.replace(0, np.nan))
    compression_score = -vol_ratio

    # 2. Institutional overnight accumulation over 10 days, risk-adjusted
    cum_overnight = overnight_ret.rolling(window=10).sum()
    overnight_score = cum_overnight.div(vol_20d.replace(0, np.nan))

    # 3. Short-term pullback inside uptrend
    pullback_score = (-ret_3d).div(vol_20d.replace(0, np.nan))

    # Rank components cross-sectionally
    comp_rank = compression_score.rank(axis=1, pct=True)
    overnight_rank = overnight_score.rank(axis=1, pct=True)
    pull_rank = pullback_score.rank(axis=1, pct=True)
    rvol_rank = rvol_20d.rank(axis=1, pct=True)

    # Composite score
    score = (
        comp_rank * p_compression_weight +
        overnight_rank * p_overnight_weight +
        pull_rank * p_pullback_weight +
        rvol_rank * p_rvol_weight
    )

    # Filter out stocks with negative medium-term trend
    trend_filter = ret_60d > 0
    score = score.where(trend_filter, 0.0)

    # Regime gate application
    if nifty_gate is not None:
        gate_matrix = pd.DataFrame(np.outer(nifty_gate.values, np.ones(close.shape[1])), index=close.index, columns=close.columns)
        score = score.where(gate_matrix > 0, 0.0)

    return score.fillna(0.0)
