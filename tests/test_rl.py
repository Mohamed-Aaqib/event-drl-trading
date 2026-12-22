import copy

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.env.folds import Fold
from src.env.timing import backtest, tradable_mask
from src.rl.rollout import rollout
from src.rl.train import fit
from tests.synth import COST, TEST_END, TEST_START, TRAIN_START, W, make_env, synthetic

FOLD = Fold("synth", TRAIN_START, TEST_START, TEST_END)


def tiny_cfg() -> dict:
    # same code path as the real grid, just small enough for CI
    cfg = copy.deepcopy(CONFIG)
    cfg["rl"]["ppo"].update(n_steps=128, batch_size=64, n_epochs=2)
    cfg["rl"]["dqn"].update(learning_starts=100, buffer_size=1000, target_update_interval=100)
    return cfg


def test_always_long_rollout_equals_buy_and_hold():
    *_, p = synthetic()
    trades = rollout(lambda o: 1, make_env(p))
    for t, g in trades.groupby("ticker"):
        q = p[p["ticker"] == t].sort_values("date").reset_index(drop=True)
        rows = q[tradable_mask(q, TEST_START, TEST_END, W)]
        expected = backtest(rows["ret_next"].to_numpy(), np.ones(len(rows)), COST)
        np.testing.assert_array_equal(g["date"].to_numpy(), rows["date"].to_numpy())
        np.testing.assert_allclose(g["net"].to_numpy(), expected["net"].to_numpy())


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_same_seed_same_trades(algo):
    *_, p = synthetic()
    cfg = tiny_cfg()
    _, a, *_ = fit(p, algo, "event", FOLD, seed=7, timesteps=400, cfg=cfg)
    _, b, *_ = fit(p, algo, "event", FOLD, seed=7, timesteps=400, cfg=cfg)
    pd.testing.assert_frame_equal(a, b)
