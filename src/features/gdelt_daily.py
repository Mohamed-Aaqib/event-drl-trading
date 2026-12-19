import numpy as np
import pandas as pd

SUMS = ["n_events", "n_conflict", "n_sanctions"]


def roll_to_sessions(ev: pd.DataFrame, sessions) -> pd.DataFrame:
    # a Saturday/Sunday/holiday bucket is news nobody could trade on until the next open session,
    # so it is folded into that session rather than dropped or pulled back to Friday
    td = pd.DataFrame({"date": pd.Series(pd.to_datetime(sessions)).drop_duplicates().sort_values()
                       .astype("datetime64[ns]").to_numpy()})
    ev = ev.copy()
    ev["bucket_day"] = ev["bucket_day"].astype("datetime64[ns]")
    ev[SUMS] = ev[SUMS].astype(float)
    ev["tone_w"] = ev["avg_tone"] * ev["n_events"]
    ev["gold_w"] = ev["avg_goldstein"] * ev["n_events"]
    m = pd.merge_asof(ev.sort_values("bucket_day"), td, left_on="bucket_day", right_on="date",
                      direction="forward").dropna(subset=["date"])
    g = m.groupby("date").agg(n_buckets=("bucket_day", "size"), tone_w=("tone_w", "sum"),
                              gold_w=("gold_w", "sum"), **{c: (c, "sum") for c in SUMS})
    return g.reset_index()


def gdelt_features(ev: pd.DataFrame, sessions, window: int, min_periods: int) -> pd.DataFrame:
    d = roll_to_sessions(ev, sessions).set_index("date")
    n = d["n_events"]
    raw = pd.DataFrame({
        "tone": d["tone_w"] / n,
        "gold": d["gold_w"] / n,
        "conflict": d["n_conflict"] / n,
        "sanction": d["n_sanctions"] / n,
        # Monday carries the whole weekend, so volume is per calendar bucket or every Monday looks like a crisis
        "volume": np.log(n / d["n_buckets"]),
    })
    # GDELT's source coverage drifts over the years; z-scoring against the trailing year keeps
    # readings comparable across time without peeking at the future
    r = raw.rolling(window, min_periods=min_periods)
    z = (raw - r.mean()) / r.std()
    return z.add_prefix("g_").add_suffix("_z").reset_index()
