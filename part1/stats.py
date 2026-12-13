"""Paired comparisons of two configurations on the same problems."""

import math

import numpy as np


def mcnemar_exact(correct_a, correct_b):
    """Two-sided exact McNemar p-value.

    Only the discordant problems count: b = solved by A only, c = solved by B
    only. Under "no difference" b follows Binomial(b + c, 1/2).
    """
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(correct_a, correct_b, n_resamples=10000, seed=0):
    """Accuracy of A minus accuracy of B, with a 95% paired bootstrap interval.

    The same problems are resampled for both configurations.
    Returns (difference, low, high).
    """
    differences = np.array(correct_a, dtype=float) - np.array(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(n_resamples, len(differences)))
    resampled_means = differences[indices].mean(axis=1)
    low, high = np.percentile(resampled_means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)
