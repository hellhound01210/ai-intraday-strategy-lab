# Name: overnight_intraday_vol_filtered_nifty200 | TopK: 10 | Reb: 10d | RegimeGate: True
# Hypothesis: Mutating the parent overnight momentum pullback strategy by incorporating an intraday exhaustion penalty and a volatility-compression filter. While overnight returns capture informed institutional accumulation, overextended intraday spikes often mean mean-reversion risk or high slippage. Subtracting excessive intraday returns over the last 5 days and penalizing extreme relative volume spikes (rvol_20d > 2.5) improves robustness during volatile regimes and boosts cross-fold consistency.
# Discovery: {'net_sharpe': 2.055, 'stress_sharpe': 1.937, 'net_cagr': 34.77, 'max_dd_pct': 10.96, 'folds_passed': 5, 'fold_sharpes': [0.33, 0.72, 1.68, 3.2, 3.28], 'annual_turnover': 17.1, 'avg_invested_pct': 69.7, 'passed': True, 'fail_reasons': []}
# Sealed OOS: {'net_sharpe': -0.112, 'stress_sharpe': -0.223, 'net_cagr': -1.92, 'max_dd_pct': 15.86, 'folds_passed': 3, 'fold_sharpes': [-0.98, 0.07, 1.19, -0.53, 0.22], 'annual_turnover': 12.88, 'avg_invested_pct': 52.4}

import numpy as np
import pandas as pd

def score_universe(panel):
    close = panel['close']
    overnight_ret = panel['overnight_ret']
    intraday_ret = panel['intraday_ret']
    ret_3d = panel['ret_3d']
    ret_60d = panel['ret_60d']
    vol_20d = panel['vol_20d']
    rvol_20d = panel['rvol_20d']
    nifty_gate = panel['nifty_3d_gate']

    # Parameters
    p_overnight_window = 10
    p_intraday_penalty_w = 0.8
    p_pullback_weight = 1.0
    p_trend_weight = 0.5

    # Cumulative overnight momentum over rebalance window
    cum_overnight = overnight_ret.rolling(window=p_overnight_window).sum()
    
    # Cumulative recent intraday returns (to penalize overextended intraday momentum/spikes)
    cum_intraday_5d = intraday_ret.rolling(window=5).sum()
    
    # Risk-adjusted components
    risk_adj_overnight = cum_overnight.div(vol_20d.replace(0, np.nan))
    intraday_exhaustion = cum_intraday_5d.div(vol_20d.replace(0, np.nan))
    risk_adj_trend = ret_60d.div(vol_20d.replace(0, np.nan))
    
    # Pullback signal: negative 3d return (buying the dip in uptrend)
    pullback_score = (-ret_3d).div(vol_20d.replace(0, np.nan))

    # Composite score: reward overnight accumulation + pullback + medium-term trend, penalize intraday exhaustion
    score = (
        risk_adj_overnight.rank(axis=1, pct=True) * 1.5 +
        pullback_score.rank(axis=1, pct=True) * p_pullback_weight +
        risk_adj_trend.rank(axis=1, pct=True) * p_trend_weight -
        intraday_exhaustion.rank(axis=1, pct=True) * p_intraday_penalty_w
    )

    # Filter out extreme volume spikes (rvol > 2.5) to avoid liquidity exhaustion / blow-off tops
    if rvol_20d is not None:
        spike_mask = rvol_20d > 2.5
        score = score.where(~spike_mask, 0.0)

    # Regime gate application
    if nifty_gate is not None:
        gate_matrix = pd.DataFrame(np.outer(nifty_gate.values, np.ones(close.shape[1])), index=close.index, columns=close.columns)
        score = score.where(gate_matrix > 0, 0.0)

    return score.fillna(0.0)
