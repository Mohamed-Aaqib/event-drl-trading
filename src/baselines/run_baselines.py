import argparse

import pandas as pd

from src.baselines.rules import buy_and_hold, momentum
from src.config import CONFIG, ROOT
from src.env.folds import make_folds
from src.env.timing import backtest, tradable_mask
from src.eval.metrics import summarize
from src.features.panel import load_panel

RULES = {"buy_hold": buy_and_hold, "momentum": momentum}


def run(panel: pd.DataFrame, cfg: dict = CONFIG, cost_bps: float | None = None) -> pd.DataFrame:
    cost = cfg["env"]["cost_bps"] if cost_bps is None else cost_bps
    out = []
    for fold in make_folds(cfg):
        for t, p in panel.groupby("ticker"):
            p = p.sort_values("date").reset_index(drop=True)
            rows = p[tradable_mask(p, fold.test_start, fold.test_end, cfg["env"]["window"])]
            if rows.empty:
                continue
            for name, rule in RULES.items():
                bt = backtest(rows["ret_next"].to_numpy(), rule(rows), cost)
                out.append({"fold": fold.name, "ticker": t, "strategy": name,
                            "days": len(rows), **summarize(bt)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-bps", type=float, default=None)
    a = ap.parse_args()

    res = run(load_panel(), cost_bps=a.cost_bps)
    tag = int(a.cost_bps if a.cost_bps is not None else CONFIG["env"]["cost_bps"])
    out = ROOT / "results" / f"baselines_{tag}bps.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    print("Sharpe by ticker:")
    print(res.pivot_table(index="ticker", columns=["fold", "strategy"], values="sharpe").round(2))
    print("\nMean across tickers:")
    print(res.groupby(["fold", "strategy"])[["ann_ret", "sharpe", "max_dd", "turnover", "exposure"]]
          .mean().round(3))
    print(f"\nsaved -> {out}")
