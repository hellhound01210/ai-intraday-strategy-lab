# Name: vol_compression_pullback_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Combines volatility compression (low vol_20d relative to vol_60d) with a short-term pullback (negative ret_3d) inside a medium-term uptrend (positive ret_60d) and relative volume expansion (rvol_20d). This captures quiet institutional accumulation before an explosive breakout while filtering noise.
# Discovery: {'net_sharpe': 2.19, 'stress_sharpe': 2.086, 'net_cagr': 39.31, 'max_dd_pct': 14.43, 'folds_passed': 4, 'fold_sharpes': [2.56, 0.53, -0.22, 4.85, 3.92], 'annual_turnover': 15.94, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': -0.09, 'stress_sharpe': -0.213, 'net_cagr': -1.49, 'max_dd_pct': 10.56, 'folds_passed': 1, 'fold_sharpes': [-0.03, 0.95, -0.44, -0.51, -0.06], 'annual_turnover': 13.07, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    vol_20d = panel['vol_20d']
    vol_60d = panel['vol_60d']
    ret_3d = panel['ret_3d']
    ret_60d = panel['ret_60d']
    rvol_20d = panel['rvol_20d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters (Max 4 free numerical parameters)
    p_compression_weight = 1.0
    p_pullback_weight = 1.2
    p_trend_weight = 0.8
    p_rvol_weight = 0.5

    # Volatility compression ratio: low 20d vol relative to 60d vol indicates coiling
    vol_ratio = vol_20d.div(vol_60d.replace(0, np.nan))
    compression_score = (-vol_ratio) # lower ratio is higher compression (better)

    # Short-term pullback inside uptrend
    pullback_score = (-ret_3d).div(vol_20d.replace(0, np.nan))
    trend_score = ret_60d.div(vol_20d.replace(0, np.nan))

    # Rank components cross-sectionally
    comp_rank = compression_score.rank(axis=1, pct=True)
    pull_rank = pullback_score.rank(axis=1, pct=True)
    trend_rank = trend_score.rank(axis=1, pct=True)
    rvol_rank = rvol_20d.rank(axis=1, pct=True)

    # Composite score
    score = (
        comp_rank * p_compression_weight +
        pull_rank * p_pullback_weight +
        trend_rank * p_trend_weight +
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

