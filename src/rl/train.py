import argparse
import json
import time

import gymnasium as gym
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO

from src.config import CONFIG, ROOT, set_seeds
from src.env.folds import Fold, make_folds
from src.env.trading_env import make_fold_envs
from src.eval.metrics import summarize
from src.features.panel import load_panel
from src.rl.rollout import rollout

ALGOS = {"ppo": PPO, "dqn": DQN}
RL = CONFIG["rl"]
MODEL_DIR = ROOT / RL["model_dir"]
RESULTS_DIR = ROOT / RL["results_dir"]
BUDGET_SEC = 240


def run_id(algo: str, arm: str, fold: str, seed: int, tag: str = "") -> str:
    return f"{algo}_{arm}{tag}_{fold}_s{seed}"


def build_model(algo: str, env: gym.Env, seed: int, rl: dict = RL):
    # the one-hot asset ID in the observation feeds the first linear layer: that is the shared
    # policy's asset embedding, so one network serves all six tickers
    return ALGOS[algo]("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                       policy_kwargs={"net_arch": list(rl["net_arch"])}, **rl[algo])


def fit(panel: pd.DataFrame, algo: str, arm: str, fold: Fold, seed: int, timesteps: int,
        cfg: dict = CONFIG):
    set_seeds(seed)
    torch.set_num_threads(1)  # bit-identical reruns, and the grid runner gets one process per core
    train_env, test_env, _ = make_fold_envs(panel, fold, cfg["arms"][arm], cfg)
    scale = cfg["rl"]["reward_scale"]
    # only the learner sees scaled rewards (daily returns ~1e-2 are tiny for DQN targets);
    # the test env is untouched, so the trades are raw net returns
    fit_env = gym.wrappers.TransformReward(train_env, lambda r: r * scale)

    model = build_model(algo, fit_env, seed, cfg["rl"])
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    secs = time.perf_counter() - t0

    # fixed step budget and the final weights: no early stopping or checkpoint picking,
    # because there is no validation split and choosing by test results would leak
    trades = rollout(lambda o: model.predict(o, deterministic=True)[0], test_env)
    return model, trades, secs, int(train_env.observation_space.shape[0])


def train_one(panel: pd.DataFrame, algo: str, arm: str, fold: Fold, seed: int, tag: str = "",
              timesteps: int | None = None, overwrite: bool = False, cfg: dict = CONFIG) -> dict:
    # panel is a parameter so the Day 6 placebo can pass a news-shuffled copy with tag="_shuf"
    rid = run_id(algo, arm, fold.name, seed, tag)
    meta_path = RESULTS_DIR / "runs" / f"{rid}.json"
    if meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text())

    steps = timesteps or cfg["rl"]["timesteps"]
    model, trades, secs, obs_dim = fit(panel, algo, arm, fold, seed, steps, cfg)
    trades = trades.assign(run_id=rid, algo=algo, arm=arm + tag, fold=fold.name, seed=seed)
    summ = pd.DataFrame({t: summarize(g) for t, g in trades.groupby("ticker")}).T

    # no scaler file: fit_scaler(panel, cols, fold.train_start, fold.test_start) rebuilds it exactly
    out = MODEL_DIR / rid
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.zip")
    (RESULTS_DIR / "trades").mkdir(parents=True, exist_ok=True)
    trades.to_parquet(RESULTS_DIR / "trades" / f"{rid}.parquet", index=False)

    meta = {"run_id": rid, "algo": algo, "arm": arm + tag, "fold": fold.name, "seed": seed,
            "timesteps": steps, "train_sec": round(secs, 1), "obs_dim": obs_dim,
            "test_days": len(trades),
            **{f"mean_{k}": float(summ[k].mean())
               for k in ("sharpe", "total_ret", "max_dd", "turnover", "exposure")},
            "sharpe_by_ticker": summ["sharpe"].round(4).to_dict()}
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))  # written last: its existence means "run finished"
    if secs > BUDGET_SEC:
        print(f"[warn] {rid} took {secs / 60:.1f} min, over the ~4 min budget: lower rl.timesteps")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="train and evaluate one RL run")
    ap.add_argument("--algo", choices=list(ALGOS), default="ppo")
    ap.add_argument("--arm", choices=list(CONFIG["arms"]), default="price")
    ap.add_argument("--fold", choices=[f.name for f in make_folds()], default="2024")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    fold = {f.name: f for f in make_folds()}[a.fold]
    m = train_one(load_panel(), a.algo, a.arm, fold, a.seed,
                  timesteps=a.timesteps, overwrite=a.overwrite)
    print(json.dumps(m, indent=2))
