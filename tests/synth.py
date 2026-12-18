from functools import cache

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.env.trading_env import TradingEnv, fit_scaler
from src.features.panel import build_panel

TICKERS = ["USO", "XLE"]
TRAIN_START = pd.Timestamp("2021-01-01")
TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2022-08-01")
COLS = CONFIG["arms"]["price"]
W = CONFIG["env"]["window"]
COST = CONFIG["env"]["cost_bps"]
TZ = CONFIG["market"]["timezone"]


def make_prices(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n)
    frames = []
    for t in TICKERS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        open_ = close * np.exp(rng.normal(0, 0.003, n))
        frames.append(pd.DataFrame({"ticker": t, "date": days, "open": open_,
                                    "high": np.maximum(open_, close), "low": np.minimum(open_, close),
                                    "close": close, "volume": 1000}))
    df = pd.concat(frames, ignore_index=True)
    df["open_ts"] = (df["date"] + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(TZ).dt.tz_convert("UTC")
    df["close_ts"] = (df["date"] + pd.Timedelta(hours=16)).dt.tz_localize(TZ).dt.tz_convert("UTC")
    return df


def make_fred(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-11-02", "2022-08-31")
    n = len(days)
    df = pd.DataFrame({"obs_date": days.tz_localize("UTC"),
                       "vix": 20 * np.exp(np.cumsum(rng.normal(0, 0.05, n))),
                       "brent": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))})
    # punch holes like real FRED holidays so the forward-fill path is exercised too
    df.loc[df.index % 25 == 0, ["vix", "brent"]] = np.nan
    return df


@cache
def synthetic():
    prices, fred = make_prices(), make_fred()
    return prices, fred, build_panel(prices, fred)


def make_env(panel, scaler=None, train=False, episode_len=None) -> TradingEnv:
    scaler = scaler or fit_scaler(panel, COLS, TRAIN_START, TEST_START)
    start, end = (TRAIN_START, TEST_START) if train else (TEST_START, TEST_END)
    return TradingEnv(panel, COLS, start, end, scaler, window=W, cost_bps=COST, episode_len=episode_len)
