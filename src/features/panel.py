import numpy as np
import pandas as pd

from src.config import CONFIG, ROOT
from src.features.event_vector import event_vector
from src.features.gdelt_daily import gdelt_features

RAW = ROOT / CONFIG["paths"]["raw"]
PROCESSED = ROOT / CONFIG["paths"]["processed"]

KEEP = ["ticker", "date", "open_ts", "close_ts", "entry_ts", "exit_ts", "entry_date", "exit_date",
        "open", "close", "ret_next", "mom_sig", "fred_obs_date"]


def _naive_day(s: pd.Series) -> pd.Series:
    # prices arrive as naive datetime64[ms], FRED/GDELT as UTC midnight; merge_asof refuses mixed resolutions
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.dt.normalize().astype("datetime64[ns]")


def arm_cols(cfg: dict = CONFIG) -> list[str]:
    return list(dict.fromkeys(c for cols in cfg["arms"].values() for c in cols))


def add_price_features(prices: pd.DataFrame, mom_lookback: int) -> pd.DataFrame:
    df = prices.copy()
    df["date"] = _naive_day(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # yfinance auto-adjust rewrites old price levels but not returns, so every feature is a log difference
    logc = np.log(df["close"])
    g = logc.groupby(df["ticker"])
    df["r1"] = g.diff()
    df["mom20"] = g.diff(20)
    df["mom60"] = g.diff(60)
    df["mom_sig"] = g.diff(mom_lookback)
    df["vol20"] = df.groupby("ticker")["r1"].transform(lambda s: s.rolling(20).std())

    # decided at close t, filled at open t+1, closed at open t+2: the agent never earns a move it already saw
    nxt = df.groupby("ticker")
    df["entry_date"] = nxt["date"].shift(-1)
    df["exit_date"] = nxt["date"].shift(-2)
    df["entry_ts"] = nxt["open_ts"].shift(-1)
    df["exit_ts"] = nxt["open_ts"].shift(-2)
    df["ret_next"] = nxt["open"].shift(-2) / nxt["open"].shift(-1) - 1
    return df


def add_macro_features(df: pd.DataFrame, fred: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    f = fred.copy()
    f["obs_date"] = _naive_day(f["obs_date"])
    f = f.sort_values("obs_date").set_index("obs_date").ffill()

    lv = np.log(f["vix"])
    roll = lv.rolling(252, min_periods=60)
    f["vix_z"] = (lv - roll.mean()) / roll.std()
    f["vix_chg5"] = lv.diff(5)
    f["brent_chg5"] = np.log(f["brent"]).diff(5)

    # VIX/Brent for day t settle after the 16:00 close, so a value only becomes usable lag_days later;
    # a backward as-of join on that availability date handles the lag and holiday gaps in one step
    f = f.reset_index()
    f["fred_avail"] = (f["obs_date"] + pd.offsets.BDay(lag_days)).astype("datetime64[ns]")
    right = (f[["fred_avail", "obs_date", "vix_z", "vix_chg5", "brent_chg5"]]
             .rename(columns={"obs_date": "fred_obs_date"}).sort_values("fred_avail"))

    out = pd.merge_asof(df.sort_values("date"), right,
                        left_on="date", right_on="fred_avail", direction="backward")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def add_gdelt_features(df: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ev = events.copy()
    ev["bucket_day"] = _naive_day(ev["bucket_day"])
    g = cfg["gdelt_features"]
    feats = gdelt_features(ev, df["date"], g["z_window"], g["z_min_periods"])
    out = df.merge(feats, on="date", how="left")
    # GDELT has outages (mid-June 2025 is the big one); once the z-scores have warmed up, a missing day
    # reads as "nothing unusual" (z = 0) so no arm loses trading days, and no future value is borrowed
    cols = [c for c in feats.columns if c != "date"]
    live = out["date"] >= feats.dropna()["date"].min()
    out.loc[live, cols] = out.loc[live, cols].fillna(0.0)
    return out


def add_event_features(df: pd.DataFrame, news: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    n = news.copy()
    n["bucket_day"] = _naive_day(n["bucket_day"])
    feats = event_vector(n, df["date"], cfg["event_vector"]["half_lives"], cfg["gdelt"]["headlines_per_day"])
    return df.merge(feats, on="date", how="left")


def build_panel(prices: pd.DataFrame, fred: pd.DataFrame, events: pd.DataFrame, news: pd.DataFrame,
                cfg: dict = CONFIG) -> pd.DataFrame:
    df = add_price_features(prices, cfg["baselines"]["momentum_lookback"])
    df = add_macro_features(df, fred, cfg["features"]["fred_lag_days"])
    df = add_gdelt_features(df, events, cfg)
    df = add_event_features(df, news, cfg)
    feats = arm_cols(cfg)
    # every arm trades exactly the same rows, so a later-starting news feature trims the price arm too
    df = df.dropna(subset=feats + ["mom_sig"]).reset_index(drop=True)
    return df[KEEP + [c for c in feats if c not in KEEP]]


def load_panel() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "panel.parquet")


if __name__ == "__main__":
    panel = build_panel(pd.read_parquet(RAW / "prices.parquet"), pd.read_parquet(RAW / "fred.parquet"),
                        pd.read_parquet(RAW / "gdelt_events_daily_full.parquet"),
                        pd.read_parquet(PROCESSED / "headline_classes.parquet"))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "panel.parquet"
    panel.to_parquet(out, index=False)
    print(panel.groupby("ticker").agg(rows=("date", "size"), start=("date", "min"), end=("date", "max")))
    print(panel[arm_cols()].describe().T[["mean", "std", "min", "max"]].round(4))
    print(f"saved {len(panel):,} rows -> {out}")
