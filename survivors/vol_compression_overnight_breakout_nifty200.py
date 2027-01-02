# Name: vol_compression_overnight_breakout_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Mutating the parent strategy by replacing the noisy short-term pullback with institutional proximity to 60-day highs (dist_high_60d). Combining volatility compression (low 20d/60d vol), cumulative overnight institutional accumulation, and structural trend proximity filters out choppy drawdowns and improves cross-fold stability while maintaining low turnover.
# Discovery: {'net_sharpe': 1.45, 'stress_sharpe': 1.339, 'net_cagr': 23.43, 'max_dd_pct': 13.46, 'folds_passed': 4, 'fold_sharpes': [3.38, 0.61, -0.56, 4.15, 1.48], 'annual_turnover': 16.55, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': 0.382, 'stress_sharpe': 0.261, 'net_cagr': 3.46, 'max_dd_pct': 10.03, 'folds_passed': 4, 'fold_sharpes': [0.44, 1.01, 0.12, 0.96, -0.71], 'annual_turnover': 12.31, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    vol_20d = panel['vol_20d']
    vol_60d = panel['vol_60d']
    ret_60d = panel['ret_60d']
    rvol_20d = panel['rvol_20d']
    overnight_ret = panel['overnight_ret']
    dist_high_60d = panel['dist_high_60d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters (Max 4 free numerical parameters)
    p_compression_weight = 1.0
    p_overnight_weight = 1.2
    p_dist_high_weight = 1.0
    p_rvol_weight = 0.5

    # 1. Volatility compression: low 20d vol relative to 60d vol
    vol_ratio = vol_20d.div(vol_60d.replace(0, np.nan))
    compression_score = -vol_ratio

    # 2. Institutional overnight accumulation over 10 days, risk-adjusted
    cum_overnight = overnight_ret.rolling(window=10).sum()
    overnight_score = cum_overnight.div(vol_20d.replace(0, np.nan))

    # 3. Proximity to 60-day highs (dist_high_60d is negative distance, closer to 0 is higher)
    dist_high_score = dist_high_sc = dist_high_60d

    # Rank components cross-sectionally
    comp_rank = compression_score.rank(axis=1, pct=True)
    overnight_rank = overnight_score.rank(axis=1, pct=True)
    dist_high_rank = dist_high_score.rank(axis=1, pct=True)
    rvol_rank = rvol_20d.rank(axis=1, pct=True)

    # Composite score
    score = (
        comp_rank * p_compression_weight +
        overnight_rank * p_overnight_weight +
        dist_high_rank * p_dist_high_weight +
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
