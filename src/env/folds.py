from dataclasses import dataclass

import pandas as pd

from src.config import CONFIG


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(cfg: dict = CONFIG) -> list[Fold]:
    # expanding window: train is [train_start, test_start), test is [test_start, test_end), ends exclusive
    start = pd.Timestamp(cfg["dates"]["start"])
    last = pd.Timestamp(cfg["dates"]["end"]) + pd.Timedelta(days=1)
    folds = []
    for y in cfg["backtest"]["test_years"]:
        test_start = pd.Timestamp(f"{y}-01-01")
        test_end = min(pd.Timestamp(f"{y + 1}-01-01"), last)
        folds.append(Fold(str(y), start, test_start, test_end))
    return folds
