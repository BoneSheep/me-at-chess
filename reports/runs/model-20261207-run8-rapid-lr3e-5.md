# Fine-tuning report

Base model: Maia-2 **rapid** · train positions 62196 · val positions 6678
Time classes: all · lr 3e-05 · early stop after epoch 5 · 113 min

| model | move-match acc | top-3 acc | NLL |
|---|---|---|---|
| Maia-2 base | 47.8% | 75.9% | 1.611 |
| fine-tuned (epoch 3) | 56.0% | 81.4% | 1.384 |

Validation = your most recent games, never seen in training.

| epoch | train loss | val acc | val top-3 | val NLL |
|---|---|---|---|---|
| 0 | – | 0.4784 | 0.7586 | 1.6111 |
| 1 | 1.5035 | 0.5517 | 0.8106 | 1.4116 |
| 2 | 1.3716 | 0.5612 | 0.8131 | 1.3853 |
| 3 | 1.3107 | 0.5600 | 0.8140 | 1.3843 |
| 4 | 1.2648 | 0.5620 | 0.8136 | 1.3898 |
| 5 | 1.2283 | 0.5587 | 0.8143 | 1.3981 |

## Detector calibration
```
{
  "threshold": 0.06943728774785995,
  "accuracy": 0.8958333333333334,
  "auc": 0.9585220953259366,
  "ruben_sides": 193,
  "opponent_sides": 191,
  "ruben_mean": 0.25956080402271736,
  "opponent_mean": -0.1036787727838553,
  "recall_ruben": 0.9015544041450777,
  "false_positive_rate": 0.1099476439790576
}```
