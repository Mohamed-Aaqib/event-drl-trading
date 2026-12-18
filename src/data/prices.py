import pandas as pd
import yfinance as yf

from src.config import CONFIG, ROOT


def fetch_prices(cfg: dict = CONFIG) -> pd.DataFrame:
    raw = yf.download(
        cfg["tickers"], start=cfg["dates"]["start"], end=cfg["dates"]["end"],
        auto_adjust=True, group_by="ticker", progress=False,
    )
    frames = []
    for t in cfg["tickers"]:
        df = raw[t].dropna(how="all").reset_index()
        df["ticker"] = t
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).lower() for c in df.columns]

    tz = cfg["market"]["timezone"]
    day = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["date"] = day
    df["open_ts"] = (day + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(tz).dt.tz_convert("UTC")
    df["close_ts"] = (day + pd.Timedelta(hours=16)).dt.tz_localize(tz).dt.tz_convert("UTC")
    return df[["ticker", "date", "open_ts", "close_ts", "open", "high", "low", "close", "volume"]]


if __name__ == "__main__":
    df = fetch_prices()
    out = ROOT / CONFIG["paths"]["raw"] / "prices.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.groupby("ticker").agg(rows=("close", "size"), start=("date", "min"), end=("date", "max")))
    print(f"saved {len(df)} rows -> {out}")
