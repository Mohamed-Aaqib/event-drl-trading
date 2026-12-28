import numpy as np
import pandas as pd

from src.config import CONFIG

COLS = ["strategy", "fold", "seed", "ticker", "date", "pos", "gross"]


def ensemble_pos(rl: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    # long unless every seed of the base agent is flat: one seed's exit is often noise, an exit
    # all seeds agree on is not. Built from the saved test trades, so nothing is retrained
    base, seeds = cfg["ensemble"]["base"], cfg["rl"]["seeds"]
    runs = rl[(rl["strategy"] == base) & rl["seed"].isin(seeds)]
    by_day = runs.groupby(["fold", "ticker", "date"])
    if runs.empty or by_day["seed"].nunique().min() < len(seeds):
        raise ValueError(f"{base} needs saved trades for every seed in rl.seeds on every test day")
    return by_day["pos"].max().reset_index()


def graph_consensus(pos: pd.DataFrame, panel: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    # a real risk-off move hits related assets together, so keep an exit only if a linked ticker is
    # also flat that day. Links: return correlation over the sessions before each month starts
    e = cfg["ensemble"]
    r1 = panel.pivot(index="date", columns="ticker", values="r1")
    wide = pos.pivot(index="date", columns="ticker", values="pos")  # test years never overlap
    if list(wide.columns) != list(r1.columns):
        raise ValueError("graph consensus needs every ticker on every test day")
    months = wide.index.to_period("M")
    flat, out = wide.to_numpy() == 0, wide.to_numpy().astype(float)
    for m in months.unique():
        c = r1[r1.index < m.start_time].tail(e["link_lookback"]).corr().to_numpy(copy=True)
        np.fill_diagonal(c, 0.0)  # a ticker cannot confirm its own exit
        rows = months == m
        # (days x tickers) @ (tickers x tickers): how many linked tickers are flat that day
        confirmed = (flat[rows].astype(int) @ (c > e["link_threshold"])) > 0
        out[rows] = np.where(flat[rows] & ~confirmed, 1.0, out[rows])  # lone exit: stay long
    graph = pd.DataFrame(out, index=wide.index, columns=wide.columns).stack().rename("pos").reset_index()
    return pos[["fold", "ticker", "date"]].merge(graph, on=["ticker", "date"])


def to_daily(pos: pd.DataFrame, panel: pd.DataFrame, name: str) -> pd.DataFrame:
    # the same row format as the agents' trades, so with_cost and every report table apply unchanged
    d = pos.merge(panel[["ticker", "date", "ret_next"]], on=["ticker", "date"], how="left")
    return d.assign(strategy=name, seed=0, gross=d["pos"] * d["ret_next"])[COLS]


def ensemble_daily(rl: pd.DataFrame, panel: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    algo = cfg["ensemble"]["base"].split("_")[0]
    pos = ensemble_pos(rl, cfg)
    return pd.concat([to_daily(pos, panel, f"{algo}_ensemble"),
                      to_daily(graph_consensus(pos, panel, cfg), panel, f"{algo}_ens_graph")],
                     ignore_index=True)
