# Pre-registered predictions (Part 1, step 4)

Written before the accuracy sweep was run. Do not edit after the sweep.

Date: TODO

## GSM8K accuracy of Fast-dLLM v2 1.5B at tau = 0.9

On the fixed 300 problems, with our prompt and answer extraction.

Predicted accuracy: TODO %

Reasoning: TODO

## Ranking of the fixed-k rules at k = 4

From the most to the least accurate on GSM8K (low_confidence, margin, random):

1. TODO
2. TODO
3. TODO

Reasoning: TODO

# Pre-registered predictions (Part 2, step 5)

Written on 2026-12-14, before any readout was evaluated on the test sets. Do not edit after the evaluation.

## Flip rate of R0-R2 under reversed options (highest first)

1. R0 (letters, zero-shot)
2. R2 (pointer head, causal mask)
3. R1 (packed markers, bidirectional option block)

Reasoning: a zero-shot 0.6B model reading option letters carries a strong letter / position bias. Under R2's causal
mask option k only sees the options before it, so its state depends on the order. In R1 every option sees all the
others; only the RoPE positions change with the order.

## Accuracy on the 17 held-out BANKING77 intents (highest first)

1. R3 (one yes/no question per option)
2. R1 (packed markers)
3. R2 (pointer head)
4. R0 (letters, zero-shot)

Reasoning: R3 scores each option through the language model head's yes / no, which carries over to label names it
was not trained on; the heads of R1 and R2 are fitted on the 60 seen intents only; the untrained 0.6B model is the
weakest.
