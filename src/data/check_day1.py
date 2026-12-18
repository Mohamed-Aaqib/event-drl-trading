import argparse

import pandas as pd

from src.config import CONFIG, ROOT

RAW = ROOT / CONFIG["paths"]["raw"]


def report(name: str, df: pd.DataFrame, time_col: str) -> None:
    print(f"\n== {name}: {len(df):,} rows")
    print(f"  {time_col}: {df[time_col].min()} -> {df[time_col].max()}  tz={df[time_col].dt.tz}")
    na = df.isna().sum()
    print(f"  NaNs: {na[na > 0].to_dict() or 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full", help="which GDELT files to check")
    a = ap.parse_args()

    prices = pd.read_parquet(RAW / "prices.parquet")
    report("prices", prices, "close_ts")
    assert not prices.duplicated(["ticker", "date"]).any(), "duplicate price rows"
    print(prices.groupby("ticker").size().to_string())

    fred = pd.read_parquet(RAW / "fred.parquet")
    report("fred", fred, "obs_date")

    heads_path = RAW / f"gdelt_headlines_{a.tag}.parquet"
    if heads_path.exists():
        heads = pd.read_parquet(heads_path)
        report("headlines", heads, "first_seen_ts")
        per_day = heads.groupby("bucket_day").size()
        print(f"  days with headlines: {len(per_day)}, per day min/median/max: "
              f"{per_day.min()}/{per_day.median():.0f}/{per_day.max()}")
        print(heads.sample(min(5, len(heads)), random_state=CONFIG["seed"])[["bucket_day", "title"]].to_string())
    else:
        print(f"\n(skipped headlines: {heads_path.name} not found)")

    ev_path = RAW / f"gdelt_events_daily_{a.tag}.parquet"
    if ev_path.exists():
        report("events_daily", pd.read_parquet(ev_path), "bucket_day")
    else:
        print(f"(skipped events: {ev_path.name} not found)")
