import numpy as np
import pandas as pd


def tradable_mask(p: pd.DataFrame, start, end, window: int) -> np.ndarray:
    # p is one ticker's panel sorted by date with a 0..n-1 index.
    # exit_date < end is the purge: the last training trades must not be paid with test-period opens.
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    m = (p["date"] >= start) & (p["exit_date"] < end) & p["ret_next"].notna()
    return m.to_numpy() & (np.arange(len(p)) >= window - 1)


def backtest(ret_next, pos, cost_bps: float, pos0: float = 0.0) -> pd.DataFrame:
    # the single P&L formula; the env reproduces it step by step and a test holds them equal
    pos = np.asarray(pos, dtype=float)
    prev = np.concatenate([[pos0], pos[:-1]])
    gross = pos * np.asarray(ret_next, dtype=float)
    cost = cost_bps / 1e4 * np.abs(pos - prev)
    return pd.DataFrame({"pos": pos, "gross": gross, "cost": cost, "net": gross - cost})
