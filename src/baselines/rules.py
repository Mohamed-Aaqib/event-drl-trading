import numpy as np
import pandas as pd


def buy_and_hold(rows: pd.DataFrame) -> np.ndarray:
    return np.ones(len(rows))


def momentum(rows: pd.DataFrame) -> np.ndarray:
    return (rows["mom_sig"].to_numpy() > 0).astype(float)
