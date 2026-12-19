import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from src.baselines.rules import momentum
from src.config import CONFIG
from src.env.timing import backtest, tradable_mask
from tests.synth import COLS, COST, TEST_END, TEST_START, W, make_env, synthetic


@pytest.mark.parametrize("arm", list(CONFIG["arms"]))
def test_passes_sb3_env_checker(arm):
    *_, p = synthetic()
    check_env(make_env(p, train=True, episode_len=60, cols=CONFIG["arms"][arm]))


def test_seeded_runs_are_identical():
    *_, p = synthetic()

    def run():
        env = make_env(p, train=True, episode_len=60)
        obs, _ = env.reset(seed=42)
        acts = np.random.default_rng(42).integers(0, 2, 50)
        return env.ticker, obs, [env.step(int(a))[1] for a in acts]

    (ta, oa, ra), (tb, ob, rb) = run(), run()
    assert ta == tb and ra == rb
    np.testing.assert_array_equal(oa, ob)


def test_env_reward_equals_backtest():
    *_, p = synthetic()
    env = make_env(p)
    env.reset(options={"ticker": "XLE"})
    g = p[p["ticker"] == "XLE"].sort_values("date").reset_index(drop=True)
    rows = g[tradable_mask(g, TEST_START, TEST_END, W)]
    pos = momentum(rows)
    rewards = [env.step(int(a))[1] for a in pos]
    expected = backtest(rows["ret_next"].to_numpy(), pos, COST)["net"].to_numpy()
    np.testing.assert_allclose(rewards, expected)


def test_observation_layout():
    *_, p = synthetic()
    env = make_env(p)
    obs, _ = env.reset(options={"ticker": "USO"})
    assert obs.shape == env.observation_space.shape
    assert obs[W * len(COLS)] == 0.0
    onehot = obs[-len(CONFIG["tickers"]):]
    assert onehot.sum() == 1 and onehot[CONFIG["tickers"].index("USO")] == 1
