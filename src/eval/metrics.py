import numpy as np
import pandas as pd

ANN = 252


def sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else 0.0


def sortino(r) -> float:
    r = np.asarray(r, dtype=float)
    down = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / down * np.sqrt(ANN)) if down > 0 else 0.0


def max_drawdown(r) -> float:
    # seed the curve with 1.0 so a loss on the very first day still registers as a drawdown
    eq = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, dtype=float))])
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def summarize(bt: pd.DataFrame) -> dict:
    net, pos = bt["net"].to_numpy(), bt["pos"].to_numpy()
    total = float(np.prod(1 + net) - 1)
    return {"total_ret": total,
            "ann_ret": float((1 + total) ** (ANN / len(net)) - 1),
            "sharpe": sharpe(net), "sortino": sortino(net), "max_dd": max_drawdown(net),
            "turnover": float(np.abs(np.diff(pos, prepend=0.0)).mean()),
            "exposure": float(pos.mean())}
