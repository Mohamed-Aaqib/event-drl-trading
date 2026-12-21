# Headline classifier report

## Model

- Base model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilingual, 118M parameters)
- Fine-tuned run: `models/minilm_lr1e4`: lr 0.0001, 10 epochs (best epoch 5), batch 32, max_len 64, seed 42, trained on cuda
- Training labels: 1,260 Claude Haiku 5.5 labels (140 more held out to pick the epoch)
- Reference set: 100 headlines labelled by Claude Opus 5.5, never used in training
- Deployed form: ONNX, dynamic INT8 with per-channel scales

## Scores and latency

| model                 |   macro_f1_vs_ref |   acc_vs_ref |   size_mb |   macro_f1_vs_teacher |   p50_ms |   p95_ms |   p99_ms |
|:----------------------|------------------:|-------------:|----------:|----------------------:|---------:|---------:|---------:|
| teacher: Haiku labels |             0.859 |         0.91 |   nan     |               nan     |  nan     |  nan     |  nan     |
| MiniLM fp32 (ONNX)    |             0.676 |         0.75 |   472.096 |                 0.721 |   28.379 |   68.186 |  147.049 |
| MiniLM int8 (ONNX)    |             0.67  |         0.74 |   119.364 |                 0.714 |   16.146 |   32.308 |   53.707 |

Latency: batch size 1, 1 thread, 1,000 runs, tokenizer included. Measure on an otherwise idle machine.

## INT8 model on the 100 reference headlines

|                   |   precision |   recall |   f1-score |   support |
|:------------------|------------:|---------:|-----------:|----------:|
| escalation        |       0.762 |    0.615 |      0.681 |        26 |
| supply_disruption |       0.8   |    0.8   |      0.8   |         5 |
| sanctions         |       0.6   |    0.75  |      0.667 |         4 |
| ceasefire         |       0.267 |    0.571 |      0.364 |         7 |
| other             |       0.87  |    0.81  |      0.839 |        58 |

| Opus reference    |   escalation |   supply_disruption |   sanctions |   ceasefire |   other |
|:------------------|-------------:|--------------------:|------------:|------------:|--------:|
| escalation        |           16 |                   0 |           0 |           6 |       4 |
| supply_disruption |            0 |                   4 |           0 |           0 |       1 |
| sanctions         |            0 |                   0 |           3 |           0 |       1 |
| ceasefire         |            1 |                   1 |           0 |           4 |       1 |
| other             |            4 |                   0 |           2 |           5 |      47 |

## All 52,540 GDELT headlines

| pred              |   headlines |   share |   mean_confidence |
|:------------------|------------:|--------:|------------------:|
| escalation        |       11570 |   0.22  |             0.904 |
| supply_disruption |        3260 |   0.062 |             0.907 |
| sanctions         |        2818 |   0.054 |             0.862 |
| ceasefire         |        4735 |   0.09  |             0.852 |
| other             |       30157 |   0.574 |             0.917 |

Headlines with top-class confidence below 0.5: 1.3%

### Share of predicted classes by year

|   year |   escalation |   supply_disruption |   sanctions |   ceasefire |   other |
|-------:|-------------:|--------------------:|------------:|------------:|--------:|
|   2019 |         0.21 |                0.07 |        0.05 |        0.08 |    0.59 |
|   2020 |         0.17 |                0.05 |        0.06 |        0.1  |    0.63 |
|   2021 |         0.19 |                0.05 |        0.05 |        0.07 |    0.65 |
|   2022 |         0.22 |                0.03 |        0.06 |        0.06 |    0.63 |
|   2023 |         0.2  |                0.03 |        0.05 |        0.06 |    0.65 |
|   2024 |         0.3  |                0.04 |        0.03 |        0.1  |    0.53 |
|   2025 |         0.23 |                0.04 |        0.08 |        0.12 |    0.54 |
|   2026 |         0.23 |                0.2  |        0.05 |        0.13 |    0.38 |
