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


def make_events(seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-11-01", "2022-08-31", freq="D")
    n = len(days)
    ev = rng.integers(100_000, 200_000, n)
    return pd.DataFrame({"bucket_day": days.tz_localize("UTC"), "n_events": ev,
                         "avg_tone": rng.normal(-2, 0.3, n), "avg_goldstein": rng.normal(0.5, 0.2, n),
                         "min_goldstein": -10.0,
                         "n_conflict": (ev * rng.uniform(0.05, 0.12, n)).astype(int),
                         "n_sanctions": (ev * rng.uniform(0.001, 0.004, n)).astype(int)})


def make_news(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-11-01", "2022-08-31", freq="D").repeat(20)
    p = rng.dirichlet(np.ones(5), len(days))
    df = pd.DataFrame(p, columns=[f"p_{c}" for c in CONFIG["labels"]["classes"]])
    df.insert(0, "bucket_day", days.tz_localize("UTC"))
    return df


@cache
def synthetic():
    prices, fred, events, news = make_prices(), make_fred(), make_events(), make_news()
    return prices, fred, events, news, build_panel(prices, fred, events, news)


def make_env(panel, scaler=None, train=False, episode_len=None, cols=COLS) -> TradingEnv:
    scaler = scaler or fit_scaler(panel, cols, TRAIN_START, TEST_START)
    start, end = (TRAIN_START, TEST_START) if train else (TEST_START, TEST_END)
    return TradingEnv(panel, cols, start, end, scaler, window=W, cost_bps=COST, episode_len=episode_len)
