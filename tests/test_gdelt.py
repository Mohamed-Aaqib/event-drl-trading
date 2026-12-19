import pandas as pd

from src.features.gdelt_daily import roll_to_sessions

FRI, SAT, SUN, MON = "2024-03-08", "2024-03-09", "2024-03-10", "2024-03-11"


def _events(days, n):
    return pd.DataFrame({"bucket_day": pd.to_datetime(list(days)), "n_events": n, "avg_tone": -2.0,
                         "avg_goldstein": 0.5, "n_conflict": [x // 10 for x in n], "n_sanctions": 1})


def test_weekend_news_lands_on_monday_not_friday():
    ev = _events([FRI, SAT, SUN, MON], [100, 200, 300, 400])
    out = roll_to_sessions(ev, pd.to_datetime([FRI, MON])).set_index("date")
    assert out.loc[FRI, "n_events"] == 100
    assert out.loc[MON, "n_events"] == 900
    assert out.loc[MON, "n_buckets"] == 3


def test_no_news_is_dropped():
    days = pd.date_range("2024-03-01", "2024-03-31", freq="D")
    ev = _events(days, list(range(1, len(days) + 1)))
    # the sessions run to Mon 1 Apr so the final weekend has a trading day to land on
    out = roll_to_sessions(ev, pd.bdate_range("2024-03-01", "2024-04-01"))
    assert out["n_events"].sum() == ev["n_events"].sum()
