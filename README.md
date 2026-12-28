# Does geopolitical news help an RL trader?

[![CI](https://github.com/Mohamed-Aaqib/event-drl-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-Aaqib/event-drl-trading/actions/workflows/ci.yml)

A walk-forward test of whether classified geopolitical news improves deep-RL agents trading six war- and
oil-exposed assets (USO, XLE, LMT, ITA, GLD, JETS). GDELT headlines are classified by a fine-tuned multilingual
MiniLM (INT8 ONNX) into escalation, supply disruption, sanctions and ceasefire. The daily class shares, decayed
over 1, 3 and 7 days, are fed to PPO and DQN agents that go long or flat each day.

**Short answer: news helps the agents but does not beat buy and hold.**

- **The classified event vector is what helps, raw GDELT does not.** Adding it raises the mean per-ticker Sharpe
  from 0.15 to 0.55 (PPO) and from 0.16 to 0.62 (DQN). Raw GDELT tone and event counts give 0.18.
- **On the equal-weight portfolio the gain is large but not conclusive:** +0.61 Sharpe for PPO and +0.71 for DQN,
  with about 95% of paired bootstrap draws above zero. The 95% intervals still include zero.
- **Buy and hold is not beaten.** It scores 0.78 per ticker and 1.32 on the portfolio. The best agent, DQN with
  events, scores 0.62 and 1.27, a portfolio difference of −0.05 (95% interval −0.69 to +0.52).
- **Costs decide it.** The agents change position every 4 days or so. With no costs, DQN with events scores 0.95
  and beats buy and hold; at 20 bps it scores 0.29.

All results are out of sample: test years 2024, 2025 and 2026 (to 16 December), 10 bps per position change,
averaged over 3 seeds. Tables and plots come from one script, `python -m src.eval.report`, and are committed in
[`results/report/`](results/report).

## Results

### Equal-weight portfolio (all six tickers, Sharpe)

| Strategy | 2024 | 2025 | 2026 | 2024-26 | Max drawdown |
|---|---|---|---|---|---|
| Buy and hold | 1.53 | 1.21 | 1.33 | **1.32** | −16.3% |
| Momentum (126-day) | 0.42 | 0.32 | 1.22 | 0.68 | −11.8% |
| PPO, price only | −0.53 | 0.92 | 0.38 | 0.37 | −16.1% |
| PPO + GDELT | 0.40 | 0.51 | 0.43 | 0.44 | −11.9% |
| PPO + events | 1.04 | 1.62 | 0.31 | 0.98 | **−10.3%** |
| DQN, price only | −0.49 | 0.91 | 1.09 | 0.57 | −11.9% |
| DQN + events | 1.49 | 1.16 | 1.34 | 1.27 | −11.1% |

"Price only" still sees VIX and Brent, so the three inputs differ only by the news features.

### Per ticker (Sharpe, mean of 3 test years × 3 seeds)

| Strategy | GLD | ITA | JETS | LMT | USO | XLE | Mean |
|---|---|---|---|---|---|---|---|
| Buy and hold | 1.37 | 0.92 | 0.70 | 0.52 | 0.63 | 0.54 | **0.78** |
| Momentum | 1.44 | 0.85 | −0.05 | 0.50 | −0.50 | −0.40 | 0.30 |
| PPO, price only | 0.72 | −0.01 | 0.13 | −0.27 | 0.35 | −0.03 | 0.15 |
| PPO + GDELT | 0.36 | −0.08 | 0.26 | −0.32 | 0.69 | 0.17 | 0.18 |
| PPO + events | 0.62 | 0.91 | 0.69 | 0.10 | 0.36 | 0.59 | 0.55 |
| DQN, price only | 0.20 | 0.44 | 0.14 | 0.02 | 0.56 | −0.37 | 0.16 |
| DQN + events | 0.94 | 0.84 | 0.19 | 0.35 | 0.80 | 0.60 | 0.62 |

| Strategy (mean per ticker) | Annual return | Sortino | Max drawdown | Daily turnover | Time long |
|---|---|---|---|---|---|
| Buy and hold | 19.4% | 1.15 | −21.1% | 0.004 | 100% |
| PPO + events | 9.7% | 0.94 | −16.8% | 0.255 | 53% |
| DQN + events | 12.4% | 1.04 | **−15.5%** | 0.227 | 51% |

The agents give up return for lower drawdowns: they are long only about half the time, in markets that mostly
rose.

### Is the difference real? Portfolio Sharpe, paired circular block bootstrap

2,000 resamples of 10-day blocks; both strategies are resampled on the same days.

| Comparison | Difference | 95% interval | Share of draws above 0 |
|---|---|---|---|
| PPO + events vs PPO price only | +0.61 | −0.14 to +1.32 | 95% |
| DQN + events vs DQN price only | +0.71 | −0.17 to +1.60 | 95% |
| PPO + events vs PPO + GDELT | +0.54 | −0.24 to +1.24 | 93% |
| PPO + GDELT vs PPO price only | +0.07 | −0.61 to +0.72 | 59% |
| DQN + events vs buy and hold | −0.05 | −0.69 to +0.52 | 43% |
| PPO + events vs buy and hold | −0.34 | −1.09 to +0.36 | 15% |

![Sharpe difference intervals](results/report/sharpe_diff_ci.png)

### Cost sensitivity (mean per-ticker Sharpe)

| Strategy | 0 bps | 10 bps | 20 bps |
|---|---|---|---|
| Buy and hold | 0.78 | 0.78 | 0.77 |
| PPO + events | 0.92 | 0.55 | 0.17 |
| DQN + events | **0.95** | 0.62 | 0.29 |
| DQN, price only | 0.63 | 0.16 | −0.30 |

![Sharpe vs cost](results/report/cost_sensitivity.png)

![Equity curves](results/report/equity_curves.png)

### News classifier

1,500 GDELT headlines were labelled by Claude Haiku 5.5 under a written guide ([`guides/LABELING.md`](guides/LABELING.md)).
100 of them were labelled independently by Claude Opus 5.5 as a reference set, which never touches training.
On those 100, the teacher labels agree with the reference at 91% accuracy, Cohen's κ 0.85 and macro-F1 0.86.

| Model | Macro-F1 vs reference | Accuracy | Size | Latency p50 / p95 |
|---|---|---|---|---|
| Haiku labels (teacher) | 0.86 | 0.91 | – | – |
| MiniLM FP32 (ONNX) | 0.68 | 0.75 | 472 MB | 28 / 68 ms |
| **MiniLM INT8 (ONNX)** | **0.67** | 0.74 | **119 MB** | **16 / 32 ms** |

Latency: 1 CPU thread, batch size 1, 1,000 runs, tokenizer included. INT8 quantisation makes the model 4× smaller
and about 1.8× faster for −0.006 macro-F1. The INT8 model classified all 52,540 headlines, 22 September 2019 to
17 December 2026.

## How it works

1. **Data.** yfinance daily prices for the six tickers, VIX and Brent from FRED (lagged one day), and GDELT through
   BigQuery: the 20 most relevant headlines per day on 8 conflict and oil themes, plus daily tone, Goldstein and
   event counts. The BigQuery script dry-runs every query first and refuses to exceed a monthly free-tier budget.
2. **Timing.** News stamped before 15:30 ET counts toward that day's close; later news counts toward the next
   session, and weekend news lands on Monday. The agent decides at the close, fills at the next open and earns the
   open-to-open return.
3. **Event vector.** For each session, the share of headlines in each of the four event classes, decayed with
   exponential half-lives of 1, 3 and 7 days: 12 features.
4. **Environment.** A Gymnasium long/flat environment. The observation is the last 20 days of features, the
   current position and a ticker one-hot. The reward is the next open-to-open return of the position minus 10 bps
   per change. Each training episode is a random ticker and a random 252-day stretch of the training years.
5. **Agents.** Stable-Baselines3 PPO and DQN, network [128, 128], 80,000 steps, seeds 0, 1 and 2. PPO is trained
   on price only, price + GDELT and price + events; DQN on price only and price + events. That makes 45 runs of
   about 4.5 minutes each on a CPU.
6. **Walk-forward.** Each test year is traded by agents trained on September 2019 to the end of the previous
   year. Feature scaling is fit on the training years only, and the last training trade must exit before the test
   year starts.
7. **Evaluation.** Sharpe, Sortino, drawdown, turnover and exposure per ticker, fold and seed. Then an
   equal-weight portfolio, paired circular block bootstrap intervals and re-pricing at 0, 10 and 20 bps.

### Leakage tests

The tests check the timing rules directly:

- trades fill after the decision
- FRED values are published before the decision day
- features computed on truncated data match those computed on the full data
- training labels end before the test year starts
- the environment never reads future rows
- every position change is charged
- headlines respect the 15:30 cutoff, and weekend news lands on Monday

The environment's reward is checked against an independent backtest, and an always-long rollout must equal buy and
hold exactly.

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
python -m src.eval.report
```

## Demo app

```bash
python -m streamlit run app.py
```

Pick an asset group, a ticker and a period. The period menu lists the eight largest escalation readings in the
test years, picked from the classifier's output rather than by hand. The app then shows:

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

GitHub Actions runs the 21 tests on every push and pull request to `main`. `data/` and `models/` are not in the
repository, so CI uses a synthetic panel ([`tests/synth.py`](tests/synth.py)). An end-to-end smoke test trains a
small PPO agent, re-prices its trades and checks that the costs match the environment's own P&L exactly. It then
computes the metrics, the portfolio and a bootstrap interval. The one test that needs the real GDELT headlines
skips itself in CI.

## Limitations

- **Seed sensitivity is large.** The three DQN + events seeds score 1.36, 0.07 and 0.44 (mean per-ticker Sharpe).
  All results here are the average of the 3 seeds, never the best one.
- **Three test years and six tickers.** The intervals are wide, and the gains from news are not significant at
  95%.
- **The labels come from an LLM.** The classifier learns Haiku's labels, which match the reference 91% of the time.
  The INT8 model reaches 0.67 macro-F1 against the reference.
- **GDELT coverage.** The 20 most relevant headlines a day are a sample, and not every relevant event makes it in.
- **Long or flat only**, with a flat 10 bps cost: no shorting, position sizing, slippage model or borrowing costs.

## Layout

```
src/data/        prices, FRED and GDELT (BigQuery with a budget guard)
src/labels/      sample headlines, validate the LLM labels, agreement stats
src/classifier/  MiniLM fine-tuning, ONNX export and INT8 quantisation, evaluation, bulk classification
src/features/    event vector, GDELT daily features, the model panel
src/env/         timing rules, walk-forward folds, the Gymnasium environment
src/baselines/   buy and hold, momentum
src/rl/          PPO and DQN training and test rollouts
src/eval/        metrics, cost re-pricing, report, plots
app.py           Streamlit demo
tests/           leakage, environment, RL and end-to-end tests on synthetic data
```
