from stable_baselines3.common.env_checker import check_env

from src.config import CONFIG, set_seeds
from src.env.folds import make_folds
from src.env.trading_env import make_fold_envs
from src.features.panel import load_panel

if __name__ == "__main__":
    set_seeds(CONFIG["seed"])
    panel = load_panel()
    fold = make_folds()[0]
    train_env, test_env, _ = make_fold_envs(panel, fold, CONFIG["arms"]["price"])
    check_env(train_env)
    print(f"fold {fold.name}: obs dim {train_env.observation_space.shape[0]}, tickers {train_env.tickers}")

    # always-long through the env must match buy_hold total_ret for this fold in the baselines CSV
    for t in test_env.tickers:
        test_env.reset(options={"ticker": t})
        equity, n, done = 1.0, 0, False
        while not done:
            _, r, term, trunc, _ = test_env.step(1)
            equity *= 1 + r
            n += 1
            done = term or trunc
        print(f"{t}: {n} steps, always-long total return {equity - 1:+.2%}")
