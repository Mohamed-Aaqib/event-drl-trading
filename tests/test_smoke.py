import numpy as np
import pandas as pd

from src.env.folds import make_folds
from src.eval.daily import KEYS, baseline_daily, with_cost
from src.eval.report import portfolio, run_metrics, sharpe_diff_ci
from src.rl.train import fit
from tests.synth import synthetic
from tests.test_rl import tiny_cfg


def test_smoke_backtest_end_to_end():
    # train -> roll out -> re-price -> metrics -> bootstrap: the Day 5-6 path on the synthetic panel
    *_, p = synthetic()
    cfg = tiny_cfg()
    cfg["dates"].update(start="2021-01-01", end="2022-07-31")
    cfg["backtest"]["test_years"] = [2022]
    fold = make_folds(cfg)[0]
    _, trades, *_ = fit(p, "ppo", "event", fold, seed=0, timesteps=256, cfg=cfg)

    rl = trades.assign(strategy="ppo_event", fold=fold.name, seed=0)[KEYS + ["date", "pos", "gross"]]
    daily = pd.concat([baseline_daily(p, cfg), rl], ignore_index=True)
    daily["pos"] = daily["pos"].astype(float)
    daily = with_cost(daily.sort_values(KEYS + ["date"]).reset_index(drop=True), cfg["env"]["cost_bps"])

    # re-pricing the agent's trades at the env's cost must reproduce the env's own net P&L exactly
    np.testing.assert_allclose(daily.loc[daily["strategy"] == "ppo_event", "net"].to_numpy(),
                               trades["net"].to_numpy())
    m = run_metrics(daily)
    assert set(m["strategy"]) == {"buy_hold", "momentum", "ppo_event"}
    assert np.isfinite(m[["sharpe", "sortino", "max_dd", "turnover"]].to_numpy()).all()
    port = portfolio(daily)
    ci = sharpe_diff_ci(port["ppo_event"], port["buy_hold"], n_boot=200, block=10, seed=0)
    assert np.isfinite(list(ci.values())).all() and ci["lo"] <= ci["hi"]
