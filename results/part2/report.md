# Part 2: readouts

| readout | seen acc | held-out acc | drop (vs R0) | TD Choice | TD Noul | UAReviews acc (majority) | ECE seen before→after | ECE held-out before→after | ECE UA before→after | flip rate | prefill tok/decision | T choice / noul | trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r0_letters | 73.8 ± 1.8 | 61.5 ± 3.7 | 12.3 (+0.0) | 31.7 ± 3.7 | 50.8 ± 4.0 | 74.5 (64.0) | 0.126 → 0.032 | 0.235 → 0.076 | 0.172 → 0.076 | 28.9 | 97 | 1.99 / 54.60 | 0 |
| r1_marker-seed1234 | 96.0 ± 0.8 | 85.1 ± 2.7 | 10.9 (-1.4) | 62.5 ± 3.9 | 73.7 ± 3.5 | 51.3 (64.0) | 0.018 → 0.009 | 0.096 → 0.073 | 0.110 → 0.043 | 3.0 | 66 | 1.38 / 0.78 | 10,093,568 |
| r2_causal-seed1234 | 96.4 ± 0.7 | 83.2 ± 2.8 | 13.2 (+0.9) | 60.8 ± 3.9 | 72.2 ± 3.6 | 66.8 (64.0) | 0.016 → 0.007 | 0.105 → 0.070 | 0.057 → 0.138 | 2.7 | 67 | 1.50 / 0.84 | 10,617,344 |
| r3_yes_no-seed1234 | 97.7 ± 0.6 | 85.6 ± 2.6 | 12.1 (-0.2) | 67.7 ± 3.7 | 81.5 ± 3.1 | 67.4 (64.0) | 0.042 → 0.020 | 0.047 → 0.078 | 0.121 → 0.051 | 0.1 | 251 | 0.68 / 0.99 | 10,092,544 |

Accuracies in %, ± the 95% normal interval. Drop = seen - held-out accuracy (points), in brackets relative to the drop of the untrained R0. Flip rate in % of the 3,080 BANKING77 test queries, options reversed, compared by name. Prefill: mean tokens per BANKING77 test decision.

R0 probability mass on the K candidate tokens: BANKING77 0.984, TD Choice 0.983, TD Noul 0.999, UAReviews 0.993.

Best held-out accuracy: r3_yes_no-seed1234 (its reliability diagram: plots/reliability_r3_yes_no-seed1234.png).

Closest trained readouts in held-out accuracy: r1_marker and r3_yes_no (gap 0.4 points); retrained with a second seed.

## Two seeds

| run | seen acc | held-out acc | TD Choice | TD Noul | UAReviews | ECE seen after | flip rate |
|---|---|---|---|---|---|---|---|
| r1_marker-seed1234 | 96.0 ± 0.8 | 85.1 ± 2.7 | 62.5 ± 3.9 | 73.7 ± 3.5 | 51.3 | 0.009 | 3.0 |
| r1_marker-seed4321 | 96.6 ± 0.7 | 84.3 ± 2.7 | 58.8 ± 3.9 | 69.8 ± 3.7 | 61.7 | 0.010 | 2.7 |
| r3_yes_no-seed1234 | 97.7 ± 0.6 | 85.6 ± 2.6 | 67.7 ± 3.7 | 81.5 ± 3.1 | 67.4 | 0.020 | 0.1 |
| r3_yes_no-seed4321 | 97.2 ± 0.7 | 85.3 ± 2.7 | 64.3 ± 3.8 | 82.3 ± 3.1 | 69.7 | 0.023 | 0.0 |
