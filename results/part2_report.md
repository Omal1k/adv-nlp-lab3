# Part 2 results: decision readouts (steps 4 and 5)

Every number below comes from `results/part2/` (raw logits in `eval/<run>/outputs.pt`, metrics in `report.json`,
step-4 checks in `checks.json`). The tables are produced by `python -m part2.evaluation.report`. Hardware: one
Tesla T4 on Kaggle, fp16 backbone, batch 16.

## Step 4: tests

| check | setting | measured | criterion | result |
|---|---|---|---|---|
| packed R3 = K separate calls | trained R3, fp32, 49 items (BANKING77 seen / held-out, Typed Decisions) | max \|Δ log π\| = 4.7e-5 | < 1e-3 | pass |
| R3 order invariance | trained R3, fp16, 500 BANKING77 test items, options reversed | max \|Δπ\| = 0.006 (max \|Δ log π\| = 0.052); 0 of 500 answers changed | equal up to fp16 rounding | pass |
| held-out intent names absent from training options | 10,910 training items (mixed train + BANKING77 val), 88 distinct option names | 0 of the 17 held-out names found (exact match) | none | pass |
| gradients reach every trainable weight | fresh adapter and heads, Trainer's optimizer, fp16 autocast + GradScaler | 16 micro-batches per readout (R1, R2, R3). First unskipped step: 3, 3, 4; next unskipped: 5, 8, 5. At both, all 196 lora_A, 196 lora_B and every head tensor (R1 1, R2 4) have a finite non-zero gradient | lora_B and heads finite non-zero at the first step the scaler does not skip, lora_A at the next one | pass |

Unit tests on a tiny random Qwen3 (`tests/test_part2_eval.py`) cover the same four properties; a deliberately broken R3
mask is caught. Full suite: 98 tests pass.

On the T4 the GradScaler skips the first 3–4 steps while its scale falls from 65,536 (overflowed gradients), and it
skips a few more later (R2: steps 4–7). A skipped step has non-finite gradients by definition, so it says nothing
about whether a gradient reaches a weight. The first version of the check looked at lora_A on the step right after the
first unskipped one; for R1 and R2 that step was skipped, and the check failed. The check now looks at the next step
the scaler does not skip, and runs 16 steps instead of 6. Because `add_lora` starts lora_B at non-zero values, lora_A
already gets a gradient at the first unskipped step (recorded as `lora_A_at_first` in `checks.json`).

## Step 5: evaluation

Predictions were recorded in `predictions.md` on 2026-12-14, before any test-set evaluation.

| readout | seen acc | held-out acc | drop (vs R0) | TD Choice | TD Noul | UAReviews acc (majority) | ECE seen before→after | ECE held-out before→after | ECE UA before→after | flip rate | prefill tok/decision | T choice / noul | trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 letters | 73.8 ± 1.8 | 61.5 ± 3.7 | 12.3 (+0.0) | 31.7 ± 3.7 | 50.8 ± 4.0 | 74.5 (64.0) | 0.126 → 0.032 | 0.235 → 0.076 | 0.172 → 0.076 | 28.9 | 97 | 1.99 / 54.60 | 0 |
| R1 marker | 96.0 ± 0.8 | 85.1 ± 2.7 | 10.9 (-1.4) | 62.5 ± 3.9 | 73.7 ± 3.5 | 51.3 (64.0) | 0.018 → 0.009 | 0.096 → 0.073 | 0.110 → 0.043 | 3.0 | 66 | 1.38 / 0.78 | 10,093,568 |
| R2 pointer | 96.4 ± 0.7 | 83.2 ± 2.8 | 13.2 (+0.9) | 60.8 ± 3.9 | 72.2 ± 3.6 | 66.8 (64.0) | 0.016 → 0.007 | 0.105 → 0.070 | 0.057 → 0.138 | 2.7 | 67 | 1.50 / 0.84 | 10,617,344 |
| R3 yes/no | 97.7 ± 0.6 | 85.6 ± 2.6 | 12.1 (-0.2) | 67.7 ± 3.7 | 81.5 ± 3.1 | 67.4 (64.0) | 0.042 → 0.020 | 0.047 → 0.078 | 0.121 → 0.051 | 0.1 | 251 | 0.68 / 0.99 | 10,092,544 |

Seed 1234 (the teammates' trained weights). Accuracies in %, ± the 95% normal interval. n: 2,400 seen, 680 held-out,
600 Typed Decisions Choices and 600 Nouls (400 cases), 1,737 UAReviews. Drop = seen − held-out accuracy in points;
in brackets, relative to the untrained R0's drop. ECE: 15 equal-width bins; "after" uses the temperature fitted on
BANKING77 val (Choices) and Typed Decisions val (Nouls); UAReviews uses the BANKING77 temperature. Flip rate: % of the
3,080 BANKING77 test queries whose predicted option text changes when the options are reversed. Prefill: mean tokens
per BANKING77 test decision. R0 puts 0.984 of its probability mass on the K letters on BANKING77 (TD Choice 0.983,
TD Noul 0.999 on yes/no, UAReviews 0.993).

Reliability diagram of the best held-out readout (R3), before and after temperature scaling:

![R3 reliability](part2/plots/reliability_r3_yes_no-seed1234.png)

Diagrams for every run are in `results/part2/plots/`.

### Second seed

R1 and R3 are the two trained readouts closest in held-out accuracy (gap 0.4 points), so both were retrained with
seed 4321 (training: R1 23 min, R3 28 min on the T4) and evaluated again.

| run | seen acc | held-out acc | TD Choice | TD Noul | UAReviews | ECE seen after | flip rate |
|---|---|---|---|---|---|---|---|
| R1 seed 1234 | 96.0 ± 0.8 | 85.1 ± 2.7 | 62.5 ± 3.9 | 73.7 ± 3.5 | 51.3 | 0.009 | 3.0 |
| R1 seed 4321 | 96.6 ± 0.7 | 84.3 ± 2.7 | 58.8 ± 3.9 | 69.8 ± 3.7 | 61.7 | 0.010 | 2.7 |
| R3 seed 1234 | 97.7 ± 0.6 | 85.6 ± 2.6 | 67.7 ± 3.7 | 81.5 ± 3.1 | 67.4 | 0.020 | 0.1 |
| R3 seed 4321 | 97.2 ± 0.7 | 85.3 ± 2.7 | 64.3 ± 3.8 | 82.3 ± 3.1 | 69.7 | 0.023 | 0.0 |

R3 is ahead of R1 on held-out intents with both seeds, by 0.5 and 1.0 points, but neither gap is significant
(paired McNemar on the 680 items: 28 vs 25 discordant, p = 0.78; 29 vs 22, p = 0.40). R3's lead on Typed Decisions
Nouls (+7.8 and +12.5 points) holds with both seeds. UAReviews accuracy of R1 moves by 10 points between seeds, so a
single-seed UAReviews number says little about R1.

### Order invariance

R3 changed the answer on 2 of 3,080 queries (seed 4321: 0). In both, the top two options were 0.016 apart in
z = z_yes − z_no, i.e. fp16 near-ties. R1 and R2 flip 3.0% and 2.7% (91 and 82 queries), about a tenth of R0's 28.9%,
and much more often on held-out intents (R1 6.0%, R2 5.9%) than on seen ones (2.1%, 1.8%). R1 and R2 are not
significantly different (paired: 72 vs 63 queries that flip only under one of them, p = 0.49).

R2 cannot be order invariant by construction: under the causal mask the hidden state at option k's last token has
attended to the options before it and not to those after, and its RoPE positions depend on its place in the list, so
reversing the list changes every option's key vector. R1's bidirectional option block removes the first cause but not
the second: options still sit at different positions. R3 puts each option in its own block with restarted position ids,
so the scores are the same function of each option regardless of order; the only difference left is fp16 rounding,
which the fp32 check shows is below 5e-5 in log π.

Prediction (R0 > R2 > R1): R0 is far above the trained readouts, as predicted; the order of R1 and R2 came out the
other way (R1 3.0 > R2 2.7), but the difference is within noise.

### Seen → held-out

Untrained R0 loses 12.3 points from seen to held-out intents. R1 loses the least, 10.9 (1.4 less than R0), R3 12.1
(0.2 less) and R2 13.2 (0.9 more). These differences are smaller than the held-out interval (±2.7), so none of the
trained readouts measurably transfers better than the untrained model's drop; they all start from about 22 points
higher. In held-out accuracy R3 ≈ R1 (85.6, 85.1) > R2 (83.2; R1 vs R2 paired p = 0.085) ≫ R0 (61.5).

Prefill cost: R1 and R2 read the context and options once, 66–67 tokens per BANKING77 decision; R3 repeats the
question per option, 251 tokens (3.8×), and took 3.8× as long on the T4 (104 s vs 27 s for the 3,080 test queries).

Prediction (R3 > R1 > R2 > R0): the measured order is the same, but R3 vs R1 is not significant with either seed.

### Does a temperature fitted on seen English intents transfer?

- Seen intents (in-distribution for the fit): ECE falls for every readout (R3 0.042 → 0.020, R1 0.018 → 0.009, R2
  0.016 → 0.007, R0 0.126 → 0.032).
- Held-out intents: partly. R0, R1 and R2 improve (R1 0.096 → 0.073, R2 0.105 → 0.070), but they stay 4–10× worse
  calibrated than on seen intents. R3 gets worse, 0.047 → 0.078: its T = 0.68 sharpens, which fits seen intents where
  R3 is under-confident, while on held-out intents it was already calibrated (diagram, middle panel).
- UAReviews (Ukrainian, a different label set): it depends on the readout. R0, R1 and R3 improve (R3 0.121 → 0.051),
  while R2 gets worse, 0.057 → 0.138, because its T = 1.50 softens probabilities on a set where it was nearly calibrated.

So a seen-intent temperature fixes in-distribution calibration but is not a reliable correction off-distribution: it
helped in 4 of the 6 trained-readout × off-distribution cases (seed 1234) and hurt in the other 2 (R3 held-out,
R2 UAReviews).

### UAReviews

Only untrained R0 clearly beats the majority share (74.5% vs 64.0%; vs R3 paired 286 vs 162, p < 0.001). R2 and R3 are
at about the majority share, and R1 is below it (51.3%; 61.7% with seed 4321). The trained readouts over-predict
"Question / Request for Help": R1 523, R2 338, R3 324 times, against 97 gold and 130 for R0. Fine-tuning on BANKING77,
where every query is a customer request, has shifted their prior towards that category.

### Typed Decisions

R0 is at chance on Nouls (50.8%, 305 yes / 295 no in gold) and its Noul temperature is 54.6, i.e. the fit flattens its
yes/no to almost 0.5. Trained readouts reach 72–82% on Nouls and 61–68% on Choices; R3 is best on both.

## Deviations from the specification, and failure cases

- R0 runs without LoRA. `add_lora` initialises lora_B randomly, not at zero, so an untrained adapter changes the model.
- R0 prompt: the original ending put about 6% of the mass on the letters (0.35 accuracy on 40 BANKING77 test items);
  the ending "Answer with only the letter of the correct option, nothing else." puts 0.98 there (0.70 on the same 40).
- R3 Nouls: the training code encodes a Noul as two questions (about "yes" and about "no"). For evaluation and the
  temperature, a Noul is read from the "yes" question only, as p = σ(z/T), with no renormalisation.
- The gradient check counts steps that the GradScaler skips (overflowed gradients) separately; see step 4.
- On Kaggle the suite reports 84 passed, 1 skipped: `tests/test_trainer.py` (14 tests) skips itself at module level
  because the Qwen2.5 tokenizer is not in Kaggle's HF cache. All 98 pass locally.
