import numpy as np
import pandas as pd

from src.features.event_vector import EVENT_CLASSES, event_vector

FRI, SAT, MON = "2024-03-08", "2024-03-09", "2024-03-11"


def _news(days, esc=1.0):
    df = pd.DataFrame({"bucket_day": pd.to_datetime(list(days))})
    for c in EVENT_CLASSES:
        df[f"p_{c}"] = esc if c == "escalation" else 0.0
    return df


def test_saturday_headline_reaches_monday_not_friday():
    out = event_vector(_news([SAT]), pd.to_datetime([FRI, MON]), [1], 20).set_index("date")
    assert out.loc[FRI, "ev_escalation_1d"] == 0
    assert out.loc[MON, "ev_escalation_1d"] > 0


def test_signal_halves_every_half_life():
    sessions = pd.bdate_range("2024-03-04", periods=12)
    out = event_vector(_news([sessions[0]] * 20), sessions, [3], 20)["ev_escalation_3d"].to_numpy()
    np.testing.assert_allclose(out[3:] / out[:-3], 0.5)
