# Name: high_beta_reversion_proximity_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Combining proximity to 60-day highs (dist_high_60d) with multi-day risk-adjusted momentum (ret_20d / vol_20d) and a short-term volatility-scaled pullback (ret_5d) captures institutional accumulation just below breakout levels, filtering out overextended names using relative volume (rvol_20d).
# Discovery: {'net_sharpe': 1.657, 'stress_sharpe': 1.538, 'net_cagr': 24.0, 'max_dd_pct': 12.27, 'folds_passed': 4, 'fold_sharpes': [0.88, 1.5, -0.74, 3.17, 2.79], 'annual_turnover': 15.54, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': -0.155, 'stress_sharpe': -0.277, 'net_cagr': -2.08, 'max_dd_pct': 20.94, 'folds_passed': 2, 'fold_sharpes': [-0.16, 1.32, -0.98, -0.48, 0.25], 'annual_turnover': 12.54, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    vol_20d = panel['vol_20d']
    ret_20d = panel['ret_20d']
    ret_5d = panel['ret_5d']
    ret_60d = panel['ret_60d']
    dist_high_60d = panel['dist_high_60d']
    rvol_20d = panel['rvol_20d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters (Max 4 free numerical parameters)
    p_dist_weight = 1.0
    p_mom_weight = 1.2
    p_pullback_weight = 0.8
    p_rvol_weight = 0.5

    # 1. Proximity to 60-day highs: dist_high_60d is negative (e.g., -0.05 means 5% below high). Closer to 0 is better.
    proximity_score = dist_high_60d

    # 2. Risk-adjusted medium-term momentum
    mom_score = ret_20d.div(vol_20d.replace(0, np.nan))

    # 3. Short-term pullback inside uptrend: negative 5d return scaled by volatility
    pullback_score = (-ret_5d).div(vol_20d.replace(0, np.nan))

    # Rank components cross-sectionally (axis=1)
    prox_rank = proximity_score.rank(axis=1, pct=True)
    mom_rank = mom_score.rank(axis=1, pct=True)
    pull_rank = pullback_score.rank(axis=1, pct=True)
    rvol_rank = rvol_20d.rank(axis=1, pct=True)

    # Composite score
    score = (
        prox_rank * p_dist_weight +
        mom_rank * p_mom_weight +
        pull_rank * p_pullback_weight +
        rvol_rank * p_rvol_weight
    )

    # Filter out stocks with negative medium-term trend (ret_60d <= 0)
    trend_filter = ret_60d > 0
    score = score.where(trend_filter, 0.0)

    # Regime gate application
    if nifty_gate is not None:
        gate_matrix = pd.DataFrame(np.outer(nifty_gate.values, np.ones(close.shape[1])), index=close.index, columns=close.columns)
        score = score.where(gate_matrix > 0, 0.0)

    return score.fillna(0.0)
