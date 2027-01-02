# Name: risk_adj_momentum_near_highs | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Combining risk-adjusted medium-term momentum (60-day return divided by 20-day volatility) with structural proximity to 60-day highs (dist_high_60d) and volume confirmation (rvol_20d) captures robust continuation anomalies in NIFTY 200 while filtering out choppy or exhausted rallies.
# Discovery: {'net_sharpe': 1.337, 'stress_sharpe': 1.227, 'net_cagr': 20.43, 'max_dd_pct': 16.52, 'folds_passed': 4, 'fold_sharpes': [3.17, 0.31, -1.24, 3.04, 2.51], 'annual_turnover': 15.7, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.406, 'stress_sharpe': 0.286, 'net_cagr': 3.63, 'max_dd_pct': 13.61, 'folds_passed': 3, 'fold_sharpes': [-0.07, 1.12, 1.2, -0.01, 0.2], 'annual_turnover': 11.95, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    ret_60d = panel['ret_60d']
    vol_20d = panel['vol_20d']
    dist_high = panel['dist_high_60d']
    rvol = panel['rvol_20d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters
    p_trend_w = 1.0
    p_dist_w = 1.0
    p_rvol_w = 0.5
    p_min_vol = 0.001

    # Risk-adjusted 60d momentum
    clean_vol = vol_20d.replace(0, np.nan).fillna(p_min_vol)
    risk_adj_mom = ret_60d.div(clean_vol)

    # Proximity to 60-day highs (dist_high_60d is typically negative or zero, closer to 0 is higher)
    # We want stocks close to their 60-day high (dist_high near 0)
    proximity_score = dist_high # higher (less negative) is better

    # Cross-sectional ranking
    mom_rank = risk_adj_mom.rank(axis=1, pct=True)
    prox_rank = proximity_score.rank(axis=1, pct=True)
    rvol_rank = rvol.rank(axis=1, pct=True)

    # Composite score
    score = (
        mom_rank * p_trend_w +
        prox_rank * p_dist_w +
        rvol_rank * p_rvol_w
    )

    # Apply NIFTY regime gate if available
    if nifty_gate is not None:
        gate_matrix = pd.DataFrame(np.outer(nifty_gate.values, np.ones(close.shape[1])), index=close.index, columns=close.columns)
        score = score.where(gate_matrix > 0, 0.0)

    return score.fillna(0.0)
