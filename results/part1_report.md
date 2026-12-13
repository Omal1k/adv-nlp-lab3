# Part 1 results

## Accuracy and decoding statistics

| configuration | GSM8K accuracy, % (95% CI) | HumanEval pass@1, % | answer tokens / pass | mean answer length | cut at 512 or empty, % | published GSM8K | published HumanEval |
|---|---|---|---|---|---|---|---|
| parent | 72.0 ± 5.1 | 61.0 | 1.00 | 309 | 4.7 | 57.0 | 42.1 |
| threshold_1.0 | 66.0 ± 5.4 | 37.2 | 0.95 | 300 | 2.7 | 62.0 | 43.9 |
| threshold_0.9 | 66.3 ± 5.3 | 36.6 | 1.25 | 299 | 2.7 |  |  |
| threshold_0.8 | 65.3 ± 5.4 |  | 1.41 | 297 | 2.3 |  |  |
| threshold_0.7 | 59.0 ± 5.6 |  | 1.57 | 301 | 4.0 |  |  |
| threshold_0.5 | 47.0 ± 5.6 |  | 1.94 | 301 | 4.0 |  |  |
| low_confidence_k2 | 62.0 ± 5.5 |  | 1.78 | 303 | 4.0 |  |  |
| low_confidence_k4 | 45.3 ± 5.6 |  | 3.33 | 301 | 8.0 |  |  |
| margin_k2 | 62.7 ± 5.5 |  | 1.78 | 300 | 3.7 |  |  |
| margin_k4 | 41.0 ± 5.6 |  | 3.32 | 297 | 7.0 |  |  |
| random_k1 | 59.0 ± 5.6 |  | 0.94 | 311 | 5.0 |  |  |
| random_k2 | 48.0 ± 5.7 |  | 1.77 | 305 | 6.7 |  |  |
| random_k4 | 27.0 ± 5.0 |  | 3.32 | 330 | 22.7 |  |  |

Published values: Fast-dLLM v2 Table 1, authors' protocol; compare the ordering, not the values.

## Paired comparison with the parent (300 GSM8K problems)

| configuration | accuracy − parent, points | 95% paired bootstrap CI | McNemar p |
|---|---|---|---|
| threshold_1.0 | -6.0 | [-11.0, -1.0] | 0.030 |
| threshold_0.9 | -5.7 | [-10.7, -0.7] | 0.040 |
| threshold_0.8 | -6.7 | [-12.0, -1.3] | 0.017 |
| threshold_0.7 | -13.0 | [-18.7, -7.3] | 0.000 |
| threshold_0.5 | -25.0 | [-30.7, -19.3] | 0.000 |
| low_confidence_k2 | -10.0 | [-15.3, -4.7] | 0.000 |
| low_confidence_k4 | -26.7 | [-33.0, -20.3] | 0.000 |
| margin_k2 | -9.3 | [-14.7, -4.0] | 0.001 |
| margin_k4 | -31.0 | [-37.0, -25.0] | 0.000 |
| random_k1 | -13.0 | [-18.7, -7.3] | 0.000 |
| random_k2 | -24.0 | [-30.3, -18.0] | 0.000 |
| random_k4 | -45.0 | [-51.3, -38.7] | 0.000 |

Thresholds with accuracy significantly below the parent (CI below 0): [1.0, 0.9, 0.8, 0.7, 0.5]

## Confidence order against random order

| k | low_confidence, % | random, % | gap, points (95% CI) |
|---|---|---|---|
| 1 | 66.0 | 59.0 | +7.0 [+2.0, +12.0] |
| 2 | 62.0 | 48.0 | +14.0 [+8.3, +19.7] |
| 4 | 45.3 | 27.0 | +18.3 [+12.0, +24.7] |
| LLaDA 8B Base, 1 token/step, 256 canvas | 70.0 | 21.3 | +48.7 |

## Speed (Tesla T4, 48 problems)

| run | batch | answer tokens/s | calls / answer token | ms / call | speedup | = calls ratio | × time-per-call ratio | accuracy (48), % |
|---|---|---|---|---|---|---|---|---|
| parent | 1 | 30.2 | 1.003 | 33.1 | 1.00 | 1.00 | 1.00 | 75.0 |
| threshold_1.0 | 1 | 26.7 | 1.009 | 37.1 | 0.89 | 0.99 | 0.89 | 72.9 |
| threshold_0.9 | 1 | 71.3 | 0.379 | 37.0 | 2.37 | 2.64 | 0.89 | 68.8 |
| threshold_0.7 | 1 | 92.1 | 0.293 | 37.1 | 3.05 | 3.42 | 0.89 | 62.5 |
| margin_k2 | 1 | 50.2 | 0.538 | 37.0 | 1.66 | 1.86 | 0.89 | 62.5 |
| parent | 4 | 79.2 | 0.320 | 39.5 | 1.00 | 1.00 | 1.00 | 75.0 |
| threshold_0.9 | 4 | 146.6 | 0.175 | 39.0 | 1.85 | 1.83 | 1.01 | 68.8 |
| parent | 16 | 247.8 | 0.094 | 43.1 | 1.00 | 1.00 | 1.00 | 75.0 |
| threshold_0.9 | 16 | 117.7 | 0.068 | 124.7 | 0.47 | 1.37 | 0.35 | 68.8 |

Diffusion settings slower than the parent at batch size 1: ['threshold_1.0']

![accuracy vs speed](plots/accuracy_vs_speed.png)

![speedup vs batch](plots/speedup_vs_batch.png)
