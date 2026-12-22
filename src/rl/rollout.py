from collections.abc import Callable

import numpy as np
import pandas as pd

from src.env.trading_env import TradingEnv


def rollout(act: Callable[[np.ndarray], int], env: TradingEnv) -> pd.DataFrame:
    # one full episode per ticker through the env itself, so the P&L is the same formula the
    # baselines use (a test holds env rewards equal to backtest())
    rows = []
    for t in env.tickers:
        obs, _ = env.reset(options={"ticker": t})
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            rows.append(info)
            done = term or trunc
    return pd.DataFrame(rows)
