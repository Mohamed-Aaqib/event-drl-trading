import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.config import CONFIG
from src.env.timing import tradable_mask

CLIP = 5.0


def fit_scaler(panel: pd.DataFrame, cols: list[str], train_start, train_end) -> dict:
    d = panel["date"]
    rows = panel[(d >= pd.Timestamp(train_start)) & (d < pd.Timestamp(train_end))]
    sd = rows[cols].std()
    return {"cols": list(cols),
            "mean": rows[cols].mean().to_numpy(np.float32),
            "std": sd.where(sd > 0, 1.0).to_numpy(np.float32)}


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, panel, feature_cols, start, end, scaler, window=20, cost_bps=10.0,
                 episode_len=None, assets=None):
        super().__init__()
        self.cols = list(feature_cols)
        if scaler["cols"] != self.cols:
            raise ValueError("scaler was fit on different columns")
        self.window, self.cost, self.episode_len = window, cost_bps / 1e4, episode_len
        # one-hot order comes from config, not from the tickers present, so it is identical in every fold
        self.assets = list(assets or CONFIG["tickers"])

        self.data = {}
        for t, p in panel.groupby("ticker"):
            p = p.sort_values("date").reset_index(drop=True)
            idx = np.flatnonzero(tradable_mask(p, start, end, window))
            if len(idx) == 0:
                continue
            X = (p[self.cols].to_numpy(np.float32) - scaler["mean"]) / scaler["std"]
            self.data[t] = {"X": np.clip(X, -CLIP, CLIP), "ret": p["ret_next"].to_numpy(),
                            "dates": p["date"].to_numpy(), "exit_dates": p["exit_date"].to_numpy(),
                            "idx": idx}
        if not self.data:
            raise ValueError(f"no tradable rows between {start} and {end}")
        self.tickers = sorted(self.data)

        n_obs = window * len(self.cols) + 1 + len(self.assets)
        self.observation_space = spaces.Box(-CLIP, CLIP, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.ticker = options.get("ticker") or self.tickers[int(self.np_random.integers(len(self.tickers)))]
        idx = self.data[self.ticker]["idx"]
        if self.episode_len and len(idx) > self.episode_len:
            s = int(self.np_random.integers(0, len(idx) - self.episode_len + 1))
            idx = idx[s:s + self.episode_len]
        self.steps, self.k, self.pos = idx, 0, 0
        return self._obs(), self._info()

    def step(self, action):
        d, i = self.data[self.ticker], self.steps[self.k]
        new = int(np.asarray(action).item())
        gross = new * d["ret"][i]
        cost = self.cost * abs(new - self.pos)
        reward = float(gross - cost)
        info = {"ticker": self.ticker, "date": d["dates"][i], "exit_date": d["exit_dates"][i],
                "pos": new, "gross": float(gross), "cost": float(cost), "net": reward}
        self.pos = new
        terminated = self.k == len(self.steps) - 1
        if not terminated:
            self.k += 1
        return self._obs(), reward, terminated, False, info

    def _obs(self) -> np.ndarray:
        # the window ends at row i itself (close of the decision day); row i+1 is never touched
        i = self.steps[self.k]
        win = self.data[self.ticker]["X"][i - self.window + 1:i + 1].ravel()
        onehot = np.zeros(len(self.assets), np.float32)
        onehot[self.assets.index(self.ticker)] = 1.0
        return np.concatenate([win, [np.float32(self.pos)], onehot]).astype(np.float32)

    def _info(self) -> dict:
        return {"ticker": self.ticker, "date": self.data[self.ticker]["dates"][self.steps[self.k]]}


def make_fold_envs(panel, fold, cols, cfg: dict = CONFIG):
    e = cfg["env"]
    scaler = fit_scaler(panel, cols, fold.train_start, fold.test_start)
    common = dict(panel=panel, feature_cols=cols, scaler=scaler, window=e["window"],
                  cost_bps=e["cost_bps"], assets=cfg["tickers"])
    train = TradingEnv(start=fold.train_start, end=fold.test_start, episode_len=e["episode_len"], **common)
    test = TradingEnv(start=fold.test_start, end=fold.test_end, episode_len=None, **common)
    return train, test, scaler
