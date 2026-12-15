# Part 2: extra analyses

From the saved scores (`python -m part2.evaluation.extras`). Intervals: 95% paired bootstrap over the queries, 2000 resamples.

## Position bias (BANKING77 test, 3,080 queries)

| run | share of answers at A ... H, % | accuracy by gold position A ... H, % | max - min, points |
|---|---|---|---|
| R0 letters | 12.7 / 10.8 / 8.1 / 13.1 / 14.9 / 8.1 / 10.6 / 21.8 | 68.8 / 70.1 / 60.7 / 77.7 / 78.3 / 58.0 / 68.1 / 86.5 | 28.5 |
| R1 markers, seed1234 | 12.4 / 12.6 / 12.1 / 12.2 / 12.6 / 12.8 / 12.4 / 12.8 | 94.4 / 92.1 / 94.9 / 93.9 / 92.8 / 92.8 / 93.5 / 94.9 | 2.8 |
| R1 markers, seed4321 | 12.4 / 13.0 / 12.1 / 12.2 / 12.4 / 12.8 / 12.5 / 12.6 | 94.7 / 93.1 / 95.9 / 94.2 / 93.5 / 92.8 / 94.0 / 93.1 | 3.2 |
| R2 pointer, seed1234 | 12.3 / 13.0 / 12.3 / 12.2 / 12.3 / 12.9 / 12.4 / 12.5 | 93.9 / 94.1 / 95.7 / 93.4 / 92.8 / 92.2 / 93.5 / 92.6 | 3.4 |
| R3 yes/no, seed1234 | 12.3 / 12.8 / 12.1 / 12.3 / 12.6 / 12.8 / 12.5 / 12.7 | 95.2 / 94.6 / 96.7 / 95.8 / 94.8 / 93.5 / 94.3 / 95.2 | 3.2 |
| R3 yes/no, seed4321 | 12.1 / 12.8 / 12.2 / 12.4 / 12.5 / 12.8 / 12.6 / 12.6 | 94.2 / 94.1 / 96.7 / 95.5 / 94.1 / 92.5 / 94.6 / 94.9 | 4.2 |

Uniform share: 12.5% per position. About 385 queries have their gold option at each position.

## Flip rate: reversal against a random reordering

| run | reversed, % (95% CI) | shuffled, % (95% CI) |
|---|---|---|
| R0 letters | 28.9 [27.3, 30.5] (890) | 29.8 [28.3, 31.5] (919) |
| R1 markers, seed1234 | 3.0 [2.3, 3.6] (91) | 2.6 [2.1, 3.2] (81) |
| R1 markers, seed4321 | 2.7 [2.2, 3.3] (84) | 2.3 [1.8, 2.8] (70) |
| R2 pointer, seed1234 | 2.7 [2.1, 3.2] (82) | 2.8 [2.2, 3.3] (85) |
| R3 yes/no, seed1234 | 0.1 [0.0, 0.2] (2) | 0.0 [0.0, 0.1] (1) |
| R3 yes/no, seed4321 | 0.0 [0.0, 0.0] (0) | 0.0 [0.0, 0.0] (0) |

In brackets the number of flipped queries. The reversal scores come from the T4 run, the shuffled ones (and their own original-order scores) from an Apple M1 Pro (MPS, fp16).

- R1 - R2, reversed: +0.29 points [-0.42, +1.01]
- R1 - R2, shuffled: -0.13 points [-0.78, +0.58]

## ECE change from the temperature, with intervals

| run | seen | held-out | UAReviews |
|---|---|---|---|
| R0 letters | 0.126 → 0.032 (-0.095 [-0.112, -0.063]) | 0.235 → 0.076 (-0.158 [-0.164, -0.127]) | 0.172 → 0.076 (-0.096 [-0.101, -0.090]) |
| R1 markers, seed1234 | 0.018 → 0.009 (-0.008 [-0.012, -0.001]) | 0.096 → 0.073 (-0.023 [-0.031, -0.008]) | 0.110 → 0.043 (-0.068 [-0.085, -0.044]) |
| R1 markers, seed4321 | 0.020 → 0.010 (-0.010 [-0.015, -0.001]) | 0.107 → 0.078 (-0.030 [-0.042, -0.015]) | 0.099 → 0.074 (-0.025 [-0.055, +0.011]) |
| R2 pointer, seed1234 | 0.016 → 0.007 (-0.009 [-0.014, +0.000]) | 0.105 → 0.070 (-0.034 [-0.041, -0.018]) | 0.057 → 0.138 (+0.080 [+0.061, +0.101]) |
| R3 yes/no, seed1234 | 0.042 → 0.020 (-0.022 [-0.024, -0.018]) | 0.047 → 0.078 (+0.030 [+0.004, +0.047]) | 0.121 → 0.051 (-0.070 [-0.084, -0.047]) |
| R3 yes/no, seed4321 | 0.032 → 0.023 (-0.009 [-0.011, -0.006]) | 0.084 → 0.087 (+0.003 [-0.010, +0.021]) | 0.225 → 0.205 (-0.021 [-0.022, -0.017]) |

An interval that excludes 0 means the temperature changed the calibration error for sure.

## Selective answering (after the temperature)

| run | seen: acc @50% / @80% / all, AURC | held-out | UAReviews |
|---|---|---|---|
| R0 letters | 92.4 / 82.3 / 73.8, 0.098 | 80.6 / 68.9 / 61.5, 0.199 | 93.2 / 82.7 / 74.5, 0.089 |
| R1 markers, seed1234 | 100.0 / 99.9 / 96.0, 0.003 | 97.6 / 92.8 / 85.1, 0.040 | 63.1 / 55.5 / 51.3, 0.369 |
| R1 markers, seed4321 | 99.8 / 99.6 / 96.6, 0.003 | 97.1 / 91.4 / 84.3, 0.047 | 81.7 / 70.3 / 61.7, 0.210 |
| R2 pointer, seed1234 | 99.9 / 99.8 / 96.4, 0.003 | 97.4 / 92.1 / 83.2, 0.045 | 88.7 / 75.7 / 66.8, 0.132 |
| R3 yes/no, seed1234 | 99.9 / 99.8 / 97.7, 0.002 | 96.5 / 90.4 / 85.6, 0.050 | 80.6 / 72.5 / 67.4, 0.174 |
| R3 yes/no, seed4321 | 99.9 / 99.7 / 97.2, 0.003 | 95.0 / 89.2 / 85.3, 0.058 | 80.8 / 74.5 / 69.7, 0.192 |

acc @c: accuracy on the share c of the queries the readout is most confident about.

## Agreement with the teacher's probabilities (Typed Decisions test)

| run | Choice KL before → after | Choice Brier after | Noul KL before → after | Noul Brier after |
|---|---|---|---|---|
| R0 letters | 3.078 → 1.438 | 0.491 | 4.497 → 0.247 | 0.207 |
| R1 markers, seed1234 | 0.594 → 0.402 | 0.162 | 0.172 → 0.210 | 0.141 |
| R1 markers, seed4321 | 0.557 → 0.335 | 0.146 | 0.165 → 0.183 | 0.139 |
| R2 pointer, seed1234 | 0.554 → 0.347 | 0.150 | 0.159 → 0.177 | 0.128 |
| R3 yes/no, seed1234 | 0.477 → 0.877 | 0.239 | 0.162 → 0.163 | 0.109 |
| R3 yes/no, seed4321 | 0.439 → 0.550 | 0.203 | 0.131 → 0.163 | 0.105 |
| uniform distribution | 0.597 | 0.287 | 0.239 | 0.199 |

KL(teacher || readout) in nats, 600 Choices and 600 Nouls; lower is closer to the teacher.
