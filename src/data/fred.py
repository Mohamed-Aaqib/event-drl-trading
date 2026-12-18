import os

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

from src.config import CONFIG, ROOT

load_dotenv(ROOT / ".env")


def fetch_fred(cfg: dict = CONFIG) -> pd.DataFrame:
    fred = Fred(api_key=os.environ["FRED_API_KEY"])
    series = {
        name: fred.get_series(sid, observation_start=cfg["dates"]["start"],
                              observation_end=cfg["dates"]["end"])
        for name, sid in cfg["fred_series"].items()
    }
    df = pd.DataFrame(series).rename_axis("obs_date").reset_index()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).dt.tz_localize("UTC")
    return df


if __name__ == "__main__":
    df = fetch_fred()
    print(df.head(5))
    out = ROOT / CONFIG["paths"]["raw"] / "fred.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.describe().T[["count", "min", "max"]])
    print(f"saved {len(df)} rows -> {out}")
