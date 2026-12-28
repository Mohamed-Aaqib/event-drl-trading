import pandas as pd

from src.baselines.rules import buy_and_hold, momentum
from src.config import CONFIG, ROOT
from src.env.folds import make_folds
from src.env.timing import tradable_mask
from src.rl.ensemble import ensemble_daily

TRADES_DIR = ROOT / CONFIG["rl"]["results_dir"] / "trades"
RULES = {"buy_hold": buy_and_hold, "momentum": momentum}
KEYS = ["strategy", "fold", "seed", "ticker"]


def rl_daily(trades_dir=TRADES_DIR) -> pd.DataFrame:
    files = sorted(trades_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no RL trades in {trades_dir}: run python -m src.rl.run_all first")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["strategy"] = df["algo"] + "_" + df["arm"]
    return df[KEYS + ["date", "pos", "gross"]]


def baseline_daily(panel: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    # the same test rows the RL agents traded, so every strategy is scored on identical days
    out = []
    for fold in make_folds(cfg):
        for t, p in panel.groupby("ticker"):
            p = p.sort_values("date").reset_index(drop=True)
            rows = p[tradable_mask(p, fold.test_start, fold.test_end, cfg["env"]["window"])]
            for name, rule in RULES.items():
                pos = rule(rows)
                out.append(pd.DataFrame({"strategy": name, "fold": fold.name, "seed": 0, "ticker": t,
                                         "date": rows["date"].to_numpy(), "pos": pos,
                                         "gross": pos * rows["ret_next"].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def load_daily(panel: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    # one row per strategy x fold x seed x ticker x test day; baselines and the ensemble get seed 0
    rl = rl_daily()
    d = pd.concat([baseline_daily(panel, cfg), rl, ensemble_daily(rl, panel, cfg)], ignore_index=True)
    d["pos"] = d["pos"].astype(float)
    return d.sort_values(KEYS + ["date"]).reset_index(drop=True)


def with_cost(daily: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    # a cost only re-prices position changes, so the same trades can be priced at any level;
    # each ticker-year starts flat, as in the env and backtest(pos0=0). Needs date order within
    # each group, which load_daily guarantees
    d = daily.copy()
    prev = d.groupby(KEYS)["pos"].shift(fill_value=0.0)
    d["cost"] = cost_bps / 1e4 * (d["pos"] - prev).abs()
    d["net"] = d["gross"] - d["cost"]
    return d
