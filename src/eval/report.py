import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, ROOT
from src.eval.daily import KEYS, load_daily, with_cost
from src.eval.metrics import max_drawdown, sharpe, summarize
from src.eval.plots import cost_sensitivity, equity_curves, sharpe_diff_intervals
from src.features.panel import load_panel

ORDER = ["buy_hold", "momentum", "ppo_price", "ppo_gdelt", "ppo_event", "dqn_price", "dqn_event", "dqn_ensemble",
         "dqn_ens_graph"]
METRICS = ["ann_ret", "sharpe", "sortino", "max_dd", "turnover", "exposure"]
# the research question first (does news help the same agent?), then "does it beat holding?"
COMPARE = [("ppo_event", "ppo_price"), ("ppo_gdelt", "ppo_price"), ("ppo_event", "ppo_gdelt"),
           ("dqn_event", "dqn_price"), ("ppo_event", "buy_hold"), ("dqn_event", "buy_hold"),
           ("dqn_ensemble", "dqn_event"), ("dqn_ensemble", "buy_hold"),
           ("dqn_ens_graph", "dqn_ensemble"), ("dqn_ens_graph", "buy_hold")]
EQUITY = ["buy_hold", "momentum", "ppo_price", "ppo_gdelt", "ppo_event"]

LOOKBACK = CONFIG["baselines"]["momentum_lookback"]
STRATEGIES = {
    "buy_hold":  ("rule", "always long: position 1 every day"),
    "momentum":  ("rule", f"long when the {LOOKBACK}-day log return > 0, else flat"),
    "ppo_price": ("PPO", "learned long/flat from price, VIX and Brent only"),
    "ppo_gdelt": ("PPO", "learned long/flat from price + GDELT tone/Goldstein/event counts"),
    "ppo_event": ("PPO", "learned long/flat from price + classifier event vector (1/3/7-day decay)"),
    "dqn_price": ("DQN", "learned long/flat from price, VIX and Brent only"),
    "dqn_event": ("DQN", "learned long/flat from price + classifier event vector (1/3/7-day decay)"),
    "dqn_ensemble": ("DQN", "dqn_event's 3 seeds combined: flat only when all 3 are flat"),
    "dqn_ens_graph": ("DQN", "dqn_ensemble, but an exit is kept only if a correlation-linked ticker also exits"),
}


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    present = list(dict.fromkeys(df.index.get_level_values(0)))
    order = [s for s in ORDER if s in present] + sorted(set(present) - set(ORDER))
    return df.reindex(order, level=0) if isinstance(df.index, pd.MultiIndex) else df.reindex(order)


def run_metrics(d: pd.DataFrame) -> pd.DataFrame:
    # one row per strategy x fold x seed x ticker: the same unit as the Day 2 and Day 5 numbers
    return pd.DataFrame([{**dict(zip(KEYS, k)), **summarize(g)} for k, g in d.groupby(KEYS)])


def metrics_table(m: pd.DataFrame) -> pd.DataFrame:
    by_fold = m.groupby(["strategy", "fold"])[METRICS].mean()
    pooled = m.groupby("strategy")[METRICS].mean().assign(fold="all").set_index("fold", append=True)
    return ordered(pd.concat([by_fold, pooled]).sort_index())


def strategy_table(metrics: pd.DataFrame) -> pd.DataFrame:
    # what each method is, next to how it actually behaved in the test years
    info = pd.DataFrame(STRATEGIES, index=["type", "method"]).T
    beh = metrics.xs("all", level="fold")[["exposure", "turnover"]].copy()
    beh["days_between_switches"] = 1 / beh["turnover"]
    return ordered(info.join(beh, how="right"))


def portfolio(d: pd.DataFrame) -> pd.DataFrame:
    # each day: equal weight across the tickers, then across seeds -> one return series per
    # strategy; the test years never overlap, so the index runs 2024 -> 2026 without gaps
    return d.groupby(["strategy", "date"])["net"].mean().unstack("strategy").sort_index()


def portfolio_table(port: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for y in sorted(set(port.index.year)):
        cols[f"sharpe_{y}"] = port[port.index.year == y].apply(lambda r: sharpe(r.dropna()))
    cols["sharpe_all"] = port.apply(lambda r: sharpe(r.dropna()))
    cols["max_dd_all"] = port.apply(lambda r: max_drawdown(r.dropna()))
    return ordered(pd.DataFrame(cols))


def sharpe_diff_ci(a, b, n_boot: int, block: int, seed: int) -> dict:
    # paired circular block bootstrap: both strategies get the same resampled ~2-week blocks, so
    # shared market moves cancel and volatility clusters stay intact
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng, n = np.random.default_rng(seed), len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, -(-n // block))
        ix = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        diffs[i] = sharpe(a[ix]) - sharpe(b[ix])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": sharpe(a) - sharpe(b), "lo": float(lo), "hi": float(hi),
            "share_above_0": float((diffs > 0).mean())}


def build(out: Path, cfg: dict = CONFIG) -> dict[str, pd.DataFrame]:
    rep, base_bps = cfg["report"], cfg["env"]["cost_bps"]
    if base_bps not in rep["costs_bps"]:
        raise ValueError("report.costs_bps must include env.cost_bps")
    daily = load_daily(load_panel(), cfg)
    priced = {c: with_cost(daily, c) for c in rep["costs_bps"]}
    main = priced[base_bps]

    metrics = metrics_table(run_metrics(main))
    strategies = strategy_table(metrics)
    costs = ordered(pd.DataFrame({c: run_metrics(d).groupby("strategy")["sharpe"].mean()
                                  for c, d in priced.items()}))
    port = portfolio(main)
    ptab = portfolio_table(port)
    ci = pd.DataFrame([{"a": a, "b": b, **sharpe_diff_ci(port[a], port[b], rep["n_boot"],
                                                         rep["block"], cfg["seed"])}
                       for a, b in COMPARE if a in port and b in port])

    out.mkdir(parents=True, exist_ok=True)
    strategies.round(3).to_csv(out / "strategies.csv")
    metrics.round(4).to_csv(out / f"metrics_{base_bps}bps.csv")
    costs.round(4).rename(columns=lambda c: f"sharpe_{c}bps").to_csv(out / "cost_sensitivity.csv")
    ptab.round(4).to_csv(out / "portfolio.csv")
    ci.round(4).to_csv(out / "sharpe_diff_ci.csv", index=False)
    equity_curves(port, [s for s in EQUITY if s in port], base_bps, out / "equity_curves.png")
    cost_sensitivity(costs, out / "cost_sensitivity.png")
    sharpe_diff_intervals(ci, out / "sharpe_diff_ci.png")
    return {"strategies": strategies, "metrics": metrics, "costs": costs, "portfolio": ptab, "ci": ci}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Day 6: every results table and plot from one script")
    ap.add_argument("--out", type=Path, default=ROOT / CONFIG["report"]["dir"])
    a = ap.parse_args()

    r = build(a.out)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 80)
    bps = CONFIG["env"]["cost_bps"]
    print("== strategies: what each one does and how it behaved (all folds pooled)")
    print(r["strategies"].round(3).to_string())
    print(f"\n== mean over tickers and seeds, all folds pooled, {bps} bps")
    print(r["metrics"].xs("all", level="fold").round(3))
    print("\n== Sharpe by fold (mean over tickers and seeds)")
    print(r["metrics"]["sharpe"].unstack("fold").pipe(ordered).round(2))
    print("\n== Sharpe vs cost (bps)")
    print(r["costs"].round(2))
    print("\n== equal-weight portfolio (seeds averaged)")
    print(r["portfolio"].round(2))
    print("\n== Sharpe difference, pooled 2024-2026, 95% block bootstrap")
    print(r["ci"].round(2).to_string(index=False))
    print(f"\nsaved tables and plots -> {a.out}")
