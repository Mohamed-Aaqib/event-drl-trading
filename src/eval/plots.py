import matplotlib

matplotlib.use("Agg")  # files only, no window: works in a terminal and in CI

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# colour = arm, line style = algorithm, so no two lines differ by colour alone
ARM_COLOR = {"price": "#257de0", "gdelt": "#f47230", "event": "#00b894",
             "ensemble": "#8e44ad", "ens_graph": "#c0392b"}
ALGO_LS = {"ppo": "-", "dqn": "-."}
BASE_STYLE = {"buy_hold": {"color": INK, "ls": "--"}, "momentum": {"color": INK2, "ls": ":"}}


def style(strategy: str) -> dict:
    if strategy in BASE_STYLE:
        return {**BASE_STYLE[strategy], "lw": 1.5}
    algo, arm = strategy.split("_", 1)
    return {"color": ARM_COLOR.get(arm, INK2), "ls": ALGO_LS.get(algo, "-"), "lw": 2.0}


def _tidy(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def equity_curves(port: pd.DataFrame, strategies: list[str], cost_bps: float, path) -> None:
    years = sorted(set(port.index.year))
    fig, axes = plt.subplots(1, len(years), figsize=(4.6 * len(years), 3.8), squeeze=False)
    for ax, y in zip(axes[0], years):
        eq = (1 + port.loc[port.index.year == y, strategies]).cumprod()
        for s in strategies:
            ax.plot(eq.index, eq[s], label=s, **style(s))
        ax.axhline(1.0, color=AXIS, lw=0.8)
        ax.set_title(f"Test {y}", color=INK, fontsize=10, loc="left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        _tidy(ax)
    axes[0][0].set_ylabel("Growth of $1", color=INK2, fontsize=9)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(strategies),
               frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle(f"Equal-weight portfolio of the 6 tickers, net of {cost_bps:g} bps, seeds averaged",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_sensitivity(cost_tab: pd.DataFrame, path) -> None:
    # cost_tab: rows = strategy, columns = cost in bps, values = mean Sharpe
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = [float(c) for c in cost_tab.columns]
    for s in cost_tab.index:
        ax.plot(x, cost_tab.loc[s].to_numpy(), marker="o", ms=5, label=s, **style(s))
    ax.axhline(0.0, color=AXIS, lw=0.8)
    ax.set_xticks(x, [f"{c:g}" for c in x])
    ax.set_xlabel("Cost per position change (bps)", color=INK2, fontsize=9)
    ax.set_ylabel("Mean Sharpe (tickers, seeds, folds)", color=INK2, fontsize=9)
    ax.set_title("Cost sensitivity", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sharpe_diff_intervals(ci: pd.DataFrame, path) -> None:
    # ci: columns a, b, diff, lo, hi; one row per comparison, first row drawn at the top
    fig, ax = plt.subplots(figsize=(7.0, 0.55 * len(ci) + 1.4))
    y = np.arange(len(ci))[::-1]
    ax.errorbar(ci["diff"], y, xerr=[ci["diff"] - ci["lo"], ci["hi"] - ci["diff"]], fmt="o",
                color=INK, ecolor=INK2, elinewidth=2, capsize=0, ms=6)
    ax.axvline(0.0, color=AXIS, lw=1)
    ax.set_yticks(y, ci["a"] + "  vs  " + ci["b"])
    ax.set_xlabel("Sharpe difference, 2024-2026 pooled (dot) with 95% block-bootstrap interval",
                  color=INK2, fontsize=9)
    ax.set_title("Is the difference distinguishable from zero?", color=INK, fontsize=11, loc="left")
    _tidy(ax, grid_axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
