import time

import altair as alt
import pandas as pd
import streamlit as st

from src.config import CONFIG, ROOT
from src.eval.daily import load_daily, with_cost
from src.eval.metrics import summarize
from src.eval.report import ORDER
from src.features.event_vector import EVENT_CLASSES

PROCESSED = ROOT / CONFIG["paths"]["processed"]
ONNX_DIR = ROOT / CONFIG["classifier"]["onnx_dir"]
REPORT = ROOT / CONFIG["report"]["dir"]
CLASSES = CONFIG["labels"]["classes"]
GROUPS = {"Oil": ["USO", "XLE"], "Defence": ["LMT", "ITA"], "Gold and airlines": ["GLD", "JETS"]}
RULES = {"buy_hold", "momentum"}
DEFAULT = ["buy_hold", "ppo_price", "ppo_event", "dqn_event", "dqn_ens_graph"]
TEST_START = pd.Timestamp(f"{CONFIG['backtest']['test_years'][0]}-01-01")

st.set_page_config(page_title="Event-driven DRL trading", layout="wide")


@st.cache_data
def load_data():
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    ev_cols = [c for c in panel.columns if c.startswith("ev_")]
    events = panel.drop_duplicates("date").set_index("date").sort_index()[ev_cols]
    return load_daily(panel), events


@st.cache_data
def load_headlines():
    path = PROCESSED / "headline_classes.parquet"
    if not path.exists():
        return None
    h = pd.read_parquet(path, columns=["bucket_day", "title", "pred"] + [f"p_{c}" for c in CLASSES])
    h["bucket_day"] = h["bucket_day"].dt.tz_localize(None)
    return h


@st.cache_resource
def load_classifier():
    from src.classifier.onnx_model import OnnxClassifier  # onnxruntime loads only when this tab is used
    return OnnxClassifier(ONNX_DIR / "model_int8.onnx", ONNX_DIR, threads=1,
                          max_len=CONFIG["classifier"]["max_len"])


@st.cache_data
def spike_dates(events: pd.DataFrame, n: int = 8, gap_days: int = 30) -> list:
    # the period menu is the largest 3-day escalation readings in the test years, at least a month apart:
    # chosen by the classifier's output, not by hand, so no hindsight goes into the demo
    s = events.loc[events.index >= TEST_START, "ev_escalation_3d"].sort_values(ascending=False)
    picked = []
    for d in s.index:
        if all(abs((d - p).days) > gap_days for p in picked):
            picked.append(d)
        if len(picked) == n:
            break
    return sorted(picked)


def backtest(daily, ticker, strategies, bps, start, end) -> pd.DataFrame:
    # positions are the pre-trained agents' saved test trades; only the cost is re-priced, from the start
    # of each test year, so a window that opens mid-year carries the agent's real position into it
    d = with_cost(daily[(daily["ticker"] == ticker) & daily["strategy"].isin(strategies)], bps)
    d = d[d["date"].between(start, end)]
    # seeds averaged: an equal blend of the 3 seeds, so pos is the share of seeds that are long
    return d.groupby(["strategy", "date"], as_index=False)[["pos", "net"]].mean()


daily, events = load_data()
sessions = events.index[events.index >= TEST_START]
rank = {s: i for i, s in enumerate(ORDER)}
options = sorted(daily["strategy"].unique(), key=lambda s: (rank.get(s, len(rank)), s))

st.title("Does geopolitical news help an RL trader?")
st.caption("Pre-trained PPO and DQN agents, walk-forward test years 2024-2026, long or flat, decided at the close "
           "and filled at the next open. A research demo, not investment advice.")

sb = st.sidebar
group = sb.radio("Asset group", list(GROUPS))
ticker = sb.selectbox("Ticker", GROUPS[group])
period = sb.selectbox("Period", [f"Escalation spike {d:%Y-%m-%d}" for d in spike_dates(events)] + ["Custom range"])
if period == "Custom range":
    picked = sb.date_input("From and to", (sessions[0].date(), sessions[-1].date()),
                           min_value=sessions[0].date(), max_value=sessions[-1].date())
    if len(picked) != 2:
        st.stop()
    start, end = map(pd.Timestamp, picked)
    centre = None
else:
    centre = pd.Timestamp(period.rsplit(" ", 1)[-1])
    k = sb.slider("Trading days either side", 10, 120, 40, step=10)
    i = sessions.get_loc(centre)
    start, end = sessions[max(i - k, 0)], sessions[min(i + k, len(sessions) - 1)]
chosen = sb.multiselect("Strategies", options, [s for s in DEFAULT if s in options])
bps = sb.slider("Cost per position change (bps)", 0, 30, int(CONFIG["env"]["cost_bps"]), step=5)
hl = sb.radio("Event-vector half-life (days)", CONFIG["event_vector"]["half_lives"], index=1, horizontal=True)
if not chosen:
    st.info("Pick at least one strategy.")
    st.stop()

x = alt.X("date:T", title=None)
marker = (alt.Chart(pd.DataFrame({"date": [centre]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="date:T")
          if centre is not None else None)


def show(chart):
    st.altair_chart(chart + marker if marker is not None else chart, width="stretch")


tab_bt, tab_news, tab_clf, tab_rep = st.tabs(["Backtest", "Headlines", "Classifier", "Full report"])

with tab_bt:
    bt = backtest(daily, ticker, chosen, bps, start, end)
    bt["equity"] = bt.groupby("strategy")["net"].transform(lambda r: (1 + r).cumprod())
    colour = alt.Color("strategy:N", sort=chosen)

    st.subheader(f"{ticker}: growth of $1, net of {bps} bps, seeds averaged")
    show(alt.Chart(bt).mark_line().encode(x, alt.Y("equity:Q", title=None, scale=alt.Scale(zero=False)), colour)
         .properties(height=280))

    st.subheader(f"Event vector, {hl}-day half-life: share of each day's headlines per class")
    ev = (events.loc[start:end, [f"ev_{c}_{hl}d" for c in EVENT_CLASSES]].set_axis(EVENT_CLASSES, axis=1)
          .rename_axis("date").reset_index().melt("date", var_name="class", value_name="share"))
    show(alt.Chart(ev).mark_line().encode(x, alt.Y("share:Q", title=None), color="class:N").properties(height=200))

    agents = [s for s in chosen if s not in RULES]
    if agents:
        st.subheader("Positions: share of the 3 seeds that are long")
        for a in agents:
            show(alt.Chart(bt[bt["strategy"] == a]).mark_area(interpolate="step-after", opacity=0.6)
                 .encode(x, alt.Y("pos:Q", title=None, scale=alt.Scale(domain=[0, 1])), colour)
                 .properties(height=60, title=a))

    st.subheader("This window")
    summ = pd.DataFrame({s: summarize(g) for s, g in bt.groupby("strategy")}).T.reindex(chosen)
    st.dataframe(summ[["total_ret", "sharpe", "max_dd", "turnover", "exposure"]].style.format(
        {"total_ret": "{:+.1%}", "sharpe": "{:.2f}", "max_dd": "{:.1%}", "turnover": "{:.3f}", "exposure": "{:.0%}"}))
    st.caption("A Sharpe over a few months is mostly noise: the pooled 2024-2026 numbers with intervals are in "
               "the Full report tab.")

    if agents:
        with st.expander("Trades of one agent and seed"):
            c1, c2 = st.columns(2)
            agent = c1.selectbox("Agent", agents)
            seed = c2.selectbox("Seed", sorted(daily.loc[daily["strategy"] == agent, "seed"].unique()))
            one = daily[(daily["ticker"] == ticker) & (daily["strategy"] == agent) & (daily["seed"] == seed)]
            prev = one.groupby("fold")["pos"].shift(fill_value=0.0)  # each test year starts flat
            t = one[(one["pos"] != prev) & one["date"].between(start, end)]
            st.dataframe(pd.DataFrame({"decided at the close of": t["date"].dt.date,
                                       "order": t["pos"].map({1.0: "buy at next open", 0.0: "sell at next open"})}),
                         hide_index=True)

with tab_news:
    h = load_headlines()
    if h is None:
        st.info("headline_classes.parquet not found: run python -m src.classifier.classify_headlines")
    else:
        win = list(sessions[(sessions >= start) & (sessions <= end)])
        day = st.select_slider("Trading day", options=win, value=centre if centre in win else win[-1],
                               format_func=lambda d: f"{d:%a %d %b %Y}")
        prev = events.index[events.index.get_loc(day) - 1]
        # session D owns every bucket after the previous session up to D, so weekend news lands on Monday
        rows = h[(h["bucket_day"] > prev) & (h["bucket_day"] <= day)].copy()
        rows["confidence"] = rows[[f"p_{c}" for c in CLASSES]].max(axis=1)
        rows = rows.assign(other=rows["pred"] == "other").sort_values(["other", "confidence"], ascending=[True, False])
        st.caption(f"{len(rows)} headlines fed the decision at the close of {day:%d %b %Y} "
                   f"(news cutoff {CONFIG['market']['news_cutoff']} ET)")
        st.dataframe(rows[["title", "pred", "confidence"]].style.format({"confidence": "{:.0%}"}), hide_index=True)

with tab_clf:
    st.dataframe(pd.read_csv(ROOT / "results" / "classifier_table.csv").round(3), hide_index=True)
    st.caption("Macro-F1 on the 100-headline gold set. Latency: 1 CPU thread, batch size 1, 1,000 runs, "
               "tokenizer included.")
    if (ONNX_DIR / "model_int8.onnx").exists():
        text = st.text_input("Try the INT8 model on any headline", "Drone strike hits oil terminal, exports halted")
        if text:
            clf = load_classifier()
            t0 = time.perf_counter()
            p = clf.predict_proba([text])[0]
            ms = (time.perf_counter() - t0) * 1e3
            st.metric("Predicted class", CLASSES[int(p.argmax())], f"{ms:.1f} ms (first call includes warm-up)",
                      delta_color="off")
            st.bar_chart(pd.Series(p, index=CLASSES, name="probability"))
    else:
        st.info("No ONNX model in models/onnx: the live classifier runs only locally.")

with tab_rep:
    st.caption("Pooled over 3 test years, 3 seeds and 6 tickers, from python -m src.eval.report")
    for name, title in [("portfolio.csv", "Equal-weight portfolio"),
                        ("sharpe_diff_ci.csv", "Sharpe differences, 95% block bootstrap"),
                        ("cost_sensitivity.csv", "Sharpe vs cost")]:
        st.markdown(f"**{title}**")
        st.dataframe(pd.read_csv(REPORT / name).round(2), hide_index=True)
    for png in ["equity_curves.png", "sharpe_diff_ci.png", "cost_sensitivity.png"]:
        st.image(str(REPORT / png), width="stretch")
