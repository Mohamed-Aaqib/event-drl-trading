import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, ROOT
from src.env.timing import backtest, tradable_mask
from src.env.trading_env import fit_scaler
from src.features.panel import arm_cols, build_panel
from tests.synth import COLS, TEST_END, TEST_START, TRAIN_START, TZ, W, make_env, synthetic

CUT = pd.Timestamp("2022-03-15")


def test_trade_happens_after_decision():
    *_, p = synthetic()
    t = p.dropna(subset=["ret_next"])
    assert (t["close_ts"] < t["entry_ts"]).all()
    assert (t["entry_ts"] < t["exit_ts"]).all()
    assert (t["date"] < t["entry_date"]).all()


def test_fred_published_before_decision_day():
    *_, p = synthetic()
    assert (p["fred_obs_date"] < p["date"]).all()


def test_features_ignore_the_future():
    # truncating the raw inputs must leave every earlier feature untouched; centred windows,
    # back-fills or full-sample normalisation would all break this
    prices, fred, events, news, full = synthetic()
    cut_utc = CUT.tz_localize("UTC")
    cut = build_panel(prices[prices["date"] <= CUT], fred[fred["obs_date"] <= cut_utc],
                      events[events["bucket_day"] <= cut_utc], news[news["bucket_day"] <= cut_utc])
    cols = arm_cols() + ["mom_sig", "fred_obs_date"]
    a = full[full["date"] <= CUT].set_index(["ticker", "date"])[cols]
    b = cut.set_index(["ticker", "date"])[cols]
    pd.testing.assert_frame_equal(a, b)


def test_train_labels_end_before_test_starts():
    *_, p = synthetic()
    for _, g in p.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        tr = g[tradable_mask(g, TRAIN_START, TEST_START, W)]
        te = g[tradable_mask(g, TEST_START, TEST_END, W)]
        assert tr["exit_date"].max() < TEST_START
        assert te["date"].min() >= TEST_START


def test_env_never_reads_the_future():
    prices, fred, events, news, pa = synthetic()
    shocked = prices.copy()
    shocked.loc[shocked["date"] > CUT, ["open", "high", "low", "close"]] *= 1.5
    pb = build_panel(shocked, fred, events, news)
    scaler = fit_scaler(pa, COLS, TRAIN_START, TEST_START)

    def rollout(panel):
        env = make_env(panel, scaler)
        obs, _ = env.reset(options={"ticker": "USO"})
        d = env.data["USO"]
        dates, exits = d["dates"][env.steps], d["exit_dates"][env.steps]
        all_obs, rewards = [obs], []
        while True:
            obs, r, term, trunc, _ = env.step(1)
            rewards.append(r)
            if term or trunc:
                break
            all_obs.append(obs)
        return dates, exits, np.array(all_obs), np.array(rewards)

    dates, exits, oa, ra = rollout(pa)
    _, _, ob, rb = rollout(pb)
    past, known = dates <= np.datetime64(CUT), exits <= np.datetime64(CUT)
    np.testing.assert_array_equal(oa[past], ob[past])
    np.testing.assert_array_equal(ra[known], rb[known])
    # guards against a vacuous pass: the shock has to show up somewhere after the cut
    assert not np.array_equal(oa[~past], ob[~past])


def test_costs_charged_on_every_change():
    bt = backtest(np.array([0.01, -0.02, 0.03, 0.01]), [0, 1, 1, 0], cost_bps=10)
    np.testing.assert_allclose(bt["cost"], [0, 0.001, 0, 0.001])
    np.testing.assert_allclose(bt["net"], [0, -0.021, 0.03, -0.001])


HEADLINES = ROOT / CONFIG["paths"]["raw"] / "gdelt_headlines_full.parquet"


@pytest.mark.skipif(not HEADLINES.exists(), reason="needs Day 1 GDELT data")
def test_headlines_respect_news_cutoff():
    # bucket D owns news from 15:30 ET on D-1 up to (not including) 15:30 ET on D
    h = pd.read_parquet(HEADLINES, columns=["bucket_day", "first_seen_ts"])
    hh, mm = map(int, CONFIG["market"]["news_cutoff"].split(":"))
    day = h["bucket_day"].dt.tz_localize(None)
    cutoff = (day + pd.Timedelta(hours=hh, minutes=mm)).dt.tz_localize(TZ)
    prev_cutoff = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=hh, minutes=mm)).dt.tz_localize(TZ)
    assert (h["first_seen_ts"] < cutoff).all()
    assert (h["first_seen_ts"] >= prev_cutoff).all()
