# Trading the headlines: does war news help an RL trader?

[![CI](https://github.com/Mohamed-Aaqib/event-drl-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-Aaqib/event-drl-trading/actions/workflows/ci.yml)

Wars, sanctions and supply shocks move oil, defence and airline stocks. This project asks whether a deep-RL agent
trades those assets better when it can read the news. It trades six of them: USO and XLE (oil), LMT and ITA
(defence), GLD (gold) and JETS (airlines).

Every day, GDELT headlines are sorted into four kinds of event (escalation, supply disruption, sanctions and
ceasefire) by a multilingual MiniLM, fine-tuned on LLM labels and quantised to INT8 ONNX. The share of each kind,
faded over 1, 3 and 7 days, goes to PPO and DQN agents. At each close they decide whether to hold the asset or
sit in cash from the next open. Everything is tested walk-forward on 2024, 2025 and 2026, years the agents never
trained on, with a 10 bps cost on every trade.

## What I found

News helps, but only once it has been classified. Adding the event vector lifts the mean per-ticker Sharpe from
0.15 to 0.55 for PPO and from 0.16 to 0.62 for DQN, while raw GDELT tone and event counts barely move it (0.18).
On the equal-weight portfolio the event agents gain 0.6 to 0.7 Sharpe over their price-only versions. About 95%
of bootstrap draws favour them, although the 95% intervals still include zero.

A single agent still doesn't beat buy and hold. The best one, DQN with events, scores 0.62 per ticker against
buy and hold's 0.78. Costs explain most of the gap: the agents switch position every four days or so, and with
no costs the same agent would score 0.95.

Many of those switches are noise, and a simple rule removes a lot of them. The two-key exit combines the three
DQN seeds and only sells when two separate checks agree: all three seeds want out, and a closely correlated asset
is out of the market that day too. It needs no retraining. On the seeds in this repo it reaches 0.90 per ticker
and 1.56 on the portfolio, against 0.78 and 1.32 for buy and hold. That is not proof of an edge. The interval
against buy and hold (−0.07 to +0.56) includes zero, and averaged over six sets of three seeds (15 of them new)
it ties buy and hold. What did hold up is that the market check improved on the plain seed ensemble in every set.

All the tables and plots below come from one script, `python -m src.eval.report`, and are committed in
[`results/report/`](results/report).

## Results

Out of sample: test years 2024, 2025 and 2026 (to 16 December), 10 bps per position change. Agent numbers are
averaged over seeds 0, 1 and 2.

### Equal-weight portfolio (all six tickers, Sharpe)

| Strategy | 2024 | 2025 | 2026 | 2024-26 | Max drawdown |
|---|---|---|---|---|---|
| Buy and hold | 1.53 | 1.21 | 1.33 | 1.32 | −16.3% |
| Momentum (126-day) | 0.42 | 0.32 | 1.22 | 0.68 | −11.8% |
| PPO, price only | −0.53 | 0.92 | 0.38 | 0.37 | −16.1% |
| PPO + GDELT | 0.40 | 0.51 | 0.43 | 0.44 | −11.9% |
| PPO + events | 1.04 | 1.62 | 0.31 | 0.98 | **−10.3%** |
| DQN, price only | −0.49 | 0.91 | 1.09 | 0.57 | −11.9% |
| DQN + events | 1.49 | 1.16 | 1.34 | 1.27 | −11.1% |
| DQN seed ensemble | 1.93 | 1.16 | 1.09 | 1.33 | −15.5% |
| DQN two-key exit | 1.85 | 1.38 | 1.58 | **1.56** | −15.7% |

"Price only" still sees VIX and Brent, so the three inputs differ only by the news features.

### Per ticker (Sharpe, mean over test years and seeds)

| Strategy | GLD | ITA | JETS | LMT | USO | XLE | Mean |
|---|---|---|---|---|---|---|---|
| Buy and hold | 1.37 | 0.92 | 0.70 | 0.52 | 0.63 | 0.54 | 0.78 |
| Momentum | 1.44 | 0.85 | −0.05 | 0.50 | −0.50 | −0.40 | 0.30 |
| PPO, price only | 0.72 | −0.01 | 0.13 | −0.27 | 0.35 | −0.03 | 0.15 |
| PPO + GDELT | 0.36 | −0.08 | 0.26 | −0.32 | 0.69 | 0.17 | 0.18 |
| PPO + events | 0.62 | 0.91 | 0.69 | 0.10 | 0.36 | 0.59 | 0.55 |
| DQN, price only | 0.20 | 0.44 | 0.14 | 0.02 | 0.56 | −0.37 | 0.16 |
| DQN + events | 0.94 | 0.84 | 0.19 | 0.35 | 0.80 | 0.60 | 0.62 |
| DQN seed ensemble | 1.24 | 1.22 | 0.59 | 0.58 | 0.67 | 0.58 | 0.81 |
| DQN two-key exit | 1.33 | 1.09 | 0.74 | 0.71 | 0.86 | 0.65 | **0.90** |

| Strategy (mean per ticker) | Annual return | Sortino | Max drawdown | Daily turnover | Time long |
|---|---|---|---|---|---|
| Buy and hold | 19.4% | 1.15 | −21.1% | 0.004 | 100% |
| PPO + events | 9.7% | 0.94 | −16.8% | 0.255 | 53% |
| DQN + events | 12.4% | 1.04 | **−15.5%** | 0.227 | 51% |
| DQN seed ensemble | 18.2% | 1.22 | −20.1% | 0.153 | 86% |
| DQN two-key exit | **23.4%** | **1.34** | −20.2% | 0.102 | 92% |

The single agents trade return for smaller drawdowns: they are long only about half the time, in markets that
mostly went up. The two-key exit is long 92% of the time, so its drawdowns look much like buy and hold's. The
difference is that it steps aside when an exit is confirmed.

### The two-key exit

A single DQN seed exits often, and many of those exits are noise: it misses part of a rally and pays to get out
and back in. The two-key exit is built from the saved test trades, with no retraining, and keeps a day in cash
only when both keys turn:

1. **Seed key.** All three DQN + events seeds are flat. One seed's exit is often a quirk of its training; an exit
   all three agree on is much rarer. This key on its own is the seed ensemble.
2. **Market key.** A linked ticker is flat that day too. Two tickers are linked when their daily returns over the
   previous 252 sessions correlate above 0.3, recomputed at the start of each month from past data only. Real
   risk-off moves tend to hit related assets together, so if no linked ticker is in cash, the position stays long.

The links turn out to be stable: USO–XLE, ITA–LMT and ITA–JETS are linked in all 36 test months, and ITA–XLE in
28. GLD is unlinked in 32 of the 36, so nearly all of its exits are overridden and it holds through the gold
rally. Of the seed ensemble's 330 exits, the market key keeps 216; it can remove exits but never adds one.

The code is about 50 lines in [`src/rl/ensemble.py`](src/rl/ensemble.py), with its settings under `ensemble:` in
`config.yaml`. The report and the app list the two strategies as `dqn_ensemble` and `dqn_ens_graph`.

### Is the difference real? Portfolio Sharpe, paired circular block bootstrap

2,000 resamples of 10-day blocks, with both strategies resampled on the same days. Every interval here includes
zero, so read the differences as suggestive rather than proven.

| Comparison | Difference | 95% interval | Share of draws above 0 |
|---|---|---|---|
| PPO + events vs PPO price only | +0.61 | −0.14 to +1.32 | 95% |
| DQN + events vs DQN price only | +0.71 | −0.17 to +1.60 | 95% |
| PPO + events vs PPO + GDELT | +0.54 | −0.24 to +1.24 | 93% |
| PPO + GDELT vs PPO price only | +0.07 | −0.61 to +0.72 | 59% |
| DQN + events vs buy and hold | −0.05 | −0.69 to +0.52 | 43% |
| PPO + events vs buy and hold | −0.34 | −1.09 to +0.36 | 15% |
| Seed ensemble vs DQN + events | +0.05 | −0.38 to +0.55 | 60% |
| Seed ensemble vs buy and hold | +0.01 | −0.45 to +0.44 | 52% |
| Two-key exit vs seed ensemble | +0.23 | −0.05 to +0.55 | 94% |
| Two-key exit vs buy and hold | +0.23 | −0.07 to +0.56 | 93% |

![Sharpe difference intervals](results/report/sharpe_diff_ci.png)

### Cost sensitivity (mean per-ticker Sharpe)

| Strategy | 0 bps | 10 bps | 20 bps |
|---|---|---|---|
| Buy and hold | 0.78 | 0.78 | 0.77 |
| PPO + events | 0.92 | 0.55 | 0.17 |
| DQN + events | 0.95 | 0.62 | 0.29 |
| DQN, price only | 0.63 | 0.16 | −0.30 |
| DQN seed ensemble | 0.99 | 0.81 | 0.64 |
| DQN two-key exit | **1.00** | **0.90** | **0.79** |

Trading less is what keeps the two-key exit standing as costs rise. At 20 bps it still edges buy and hold
(0.79 against 0.77), while the single DQN agent falls to 0.29.

![Sharpe vs cost](results/report/cost_sensitivity.png)

Equity curves of the PPO agents and the two baselines, by test year:

![Equity curves](results/report/equity_curves.png)

### News classifier

1,500 GDELT headlines were labelled by Claude Haiku 5.5 following a written guide
([`guides/LABELING.md`](guides/LABELING.md)). Claude Opus 5.5 labelled 100 of them independently as a reference
set that never touches training. On those 100, Haiku agrees with the reference 91% of the time (Cohen's κ 0.85,
macro-F1 0.86).

| Model | Macro-F1 vs reference | Accuracy | Size | Latency p50 / p95 |
|---|---|---|---|---|
| Haiku labels (teacher) | 0.86 | 0.91 | – | – |
| MiniLM FP32 (ONNX) | 0.68 | 0.75 | 472 MB | 28 / 68 ms |
| **MiniLM INT8 (ONNX)** | **0.67** | 0.74 | **119 MB** | **16 / 32 ms** |

Latency is measured on one CPU thread at batch size 1 over 1,000 runs, tokenizer included. Quantising to INT8
makes the model 4× smaller and about 1.8× faster for a 0.006 drop in macro-F1. The INT8 model then classified
all 52,540 headlines from 22 September 2019 to 17 December 2026.

## How it works

1. **Data.** Daily prices for the six tickers from yfinance, VIX and Brent from FRED (lagged one day), and GDELT
   through BigQuery: the 20 most relevant headlines a day on 8 conflict and oil themes, plus daily tone,
   Goldstein and event counts. The BigQuery script dry-runs every query first and refuses to go over a monthly
   free-tier budget.
2. **Timing.** News stamped before 15:30 ET counts toward that day's close, later news toward the next session,
   and weekend news lands on Monday. The agent decides at the close, fills at the next open and earns the
   open-to-open return.
3. **Event vector.** For each session, the share of headlines in each of the four event classes, decayed with
   half-lives of 1, 3 and 7 days: 12 features.
4. **Environment.** A Gymnasium long/flat environment. The agent sees the last 20 days of features, its current
   position and a ticker one-hot. Its reward is the next open-to-open return of its position, minus 10 bps for
   every change. Each training episode is a random ticker over a random 252-day stretch of the training years.
5. **Agents.** Stable-Baselines3 PPO and DQN with a [128, 128] network, 80,000 steps and seeds 0, 1 and 2. PPO
   is trained on price only, price + GDELT and price + events, and DQN on price only and price + events: 45 runs
   of about 4.5 minutes each on a CPU.
6. **Walk-forward.** Each test year is traded by agents trained from September 2019 to the end of the year
   before. Feature scaling is fit on the training years only, and the last training trade must close before the
   test year starts.
7. **Combining seeds.** The seed ensemble and the two-key exit are built from the saved test trades of DQN +
   events, so they add no training.
8. **Evaluation.** Sharpe, Sortino, drawdown, turnover and exposure per ticker, year and seed, then an
   equal-weight portfolio, paired block-bootstrap intervals and re-pricing at 0, 10 and 20 bps.

### Leakage tests

The timing rules are tested directly. The tests check that:

- trades fill after the decision
- FRED values are published before the decision day
- features computed on truncated data match those computed on the full data
- training labels end before the test year starts
- the environment never reads future rows
- every position change is charged
- headlines respect the 15:30 cutoff, and weekend news lands on Monday

The environment's reward is also checked against an independent backtest, and an always-long rollout has to
match buy and hold exactly.

## Reproduce

Python 3.11. The data, models and keys stay local: `data/`, `models/` and `.env` are git-ignored.

```bash
python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash); Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`.env` needs `FRED_API_KEY` and `GCP_PROJECT`; BigQuery uses your Google Cloud login.

```bash
# data
python -m src.data.prices
python -m src.data.fred
python -m src.data.gdelt              # dry run: prints the GB each query would scan
python -m src.data.gdelt --execute
python -m src.data.check_day1

# labels (the labelling itself is done by Claude, see guides/label_prompts.md)
python -m src.labels.sample
python -m src.labels.check_labels     # writes labels/dataset.csv and results/label_agreement.json

# classifier
python -m src.classifier.train --lr 1e-4 --out models/minilm_lr1e4
python -m src.classifier.export_onnx
python -m src.classifier.evaluate
python -m src.classifier.classify_headlines

# features, baselines, agents, report
python -m src.features.panel
python -m src.baselines.run_baselines
python -m src.rl.run_all --jobs 4     # resumes if interrupted
python -m src.eval.report             # also builds the seed ensemble and the two-key exit
```

## Demo app

```bash
python -m streamlit run app.py
```

Pick an asset group, a ticker and a period. The period menu lists the eight largest escalation readings in the
test years, taken from the classifier's output rather than picked by hand. The app then shows:

- each strategy's equity curve, re-priced at any cost from 0 to 30 bps
- the event vector at a 1, 3 or 7-day half-life
- each agent's position, as the share of its 3 seeds that are long
- the trades of one agent and seed
- the headlines behind any day's decision
- the INT8 classifier running live on any headline you type
- the full report

The app reads the saved test trades, so it needs the local `data/processed/` and `models/onnx/`.

## Tests and CI

```bash
python -m pytest -q
```

GitHub Actions runs the 21 tests on every push and pull request to `main`. Since `data/` and `models/` are not in
the repository, CI uses a synthetic panel ([`tests/synth.py`](tests/synth.py)). An end-to-end smoke test trains
a small PPO agent, re-prices its trades and checks that the costs match the environment's own P&L exactly, then
computes the metrics, the portfolio and a bootstrap interval. The one test that needs the real GDELT headlines
skips itself in CI.

## Limitations

- **Seeds matter a lot.** The three DQN + events seeds score 1.36, 0.07 and 0.44 (mean per-ticker Sharpe), so
  every result here averages the three rather than picking the best. Seeds 0, 1 and 2 also turned out to be a
  good draw for the two-key exit. In a separate check, 15 more seeds were trained with the same data and settings
  (not committed here) and grouped into six sets of three. Averaged over those sets, the two-key exit scored 0.75
  per ticker and 1.30 on the portfolio, level with buy and hold (0.78 and 1.32). It still beat the plain seed
  ensemble's portfolio Sharpe in all six sets, by +0.01 to +0.26.
- **A short test.** Three test years and six tickers give wide intervals, and none of the gains is significant
  at 95%. Several other ways of combining the agents were tried and dropped before this one, which flatters the
  one that is kept. The average over fresh seeds is the fairer number.
- **The classifier's training headlines overlap the test years.** 42% of the 1,500 labelled headlines are from
  2024-26. The labels describe only what each headline says, never what prices did, so no returns leak. But the
  classifier has seen test-period wording, and a stricter version would label pre-2024 headlines only.
- **The labels come from an LLM.** The classifier learns Haiku's labels, which match the reference 91% of the
  time, and the INT8 model reaches 0.67 macro-F1 against the reference.
- **GDELT coverage.** The 20 most relevant headlines a day are a sample, and not every relevant event makes it in.
- **Mostly rising markets.** These assets mostly went up in 2024-26. A long/flat agent earns its keep by
  avoiding falls, and this test had few of them.
- **Long or flat only**, with a flat 10 bps cost: no shorting, position sizing, slippage model or borrowing costs.
  10 bps is probably on the high side for very liquid ETFs like GLD and XLE.

## Layout

```
src/data/        prices, FRED and GDELT (BigQuery with a budget guard)
src/labels/      sample headlines, validate the LLM labels, agreement stats
src/classifier/  MiniLM fine-tuning, ONNX export and INT8 quantisation, evaluation, bulk classification
src/features/    event vector, GDELT daily features, the model panel
src/env/         timing rules, walk-forward folds, the Gymnasium environment
src/baselines/   buy and hold, momentum
src/rl/          PPO and DQN training and test rollouts, the seed ensemble and two-key exit
src/eval/        metrics, cost re-pricing, report, plots
app.py           Streamlit demo
tests/           leakage, environment, RL and end-to-end tests on synthetic data
```
