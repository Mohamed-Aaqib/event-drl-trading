import pandas as pd

EVENT_CLASSES = ["escalation", "supply_disruption", "sanctions", "ceasefire"]


def event_vector(news: pd.DataFrame, sessions, half_lives: list[int], per_day: int) -> pd.DataFrame:
    td = pd.DataFrame({"date": pd.Series(pd.to_datetime(sessions)).drop_duplicates().sort_values()
                       .astype("datetime64[ns]").to_numpy()})
    probs = [f"p_{c}" for c in EVENT_CLASSES]
    n = news[["bucket_day"] + probs].copy()
    n["bucket_day"] = n["bucket_day"].astype("datetime64[ns]")
    m = pd.merge_asof(n.sort_values("bucket_day"), td, left_on="bucket_day", right_on="date",
                      direction="forward").dropna(subset=["date"])
    g = m.groupby("date")
    # expected count of class-c headlines per calendar day, out of the daily cap: a weekend folded into
    # Monday is averaged over its buckets, and a GDELT outage day reads as zero news, which is what was seen
    daily = g[probs].sum().div(g["bucket_day"].nunique() * per_day, axis=0)
    daily = daily.reindex(td["date"], fill_value=0.0)

    out = {}
    for h in half_lives:
        # recursive EWMA only ever blends today into yesterday's value, so it cannot see forward
        e = daily.ewm(halflife=h, adjust=False).mean()
        for c in EVENT_CLASSES:
            out[f"ev_{c}_{h}d"] = e[f"p_{c}"]
    return pd.DataFrame(out).rename_axis("date").reset_index()
