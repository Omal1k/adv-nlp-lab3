"""Accuracy, MRR and flip rate of a readout.

Everything is computed from option logits ([samples, max options], -inf for missing options), so the metric
functions need no model. `evaluate` runs a readout over a split and its reordered copy (see part2.data.base)
and returns the metrics.

    accuracy     the highest logit is the correct option
    mrr          mean of 1 / rank of the correct option, choice questions only: with 2 options (yes / no) it is
                 0.5 * (1 + accuracy) and adds nothing. Rank is 1 + the number of options with a higher logit.
    flip_rate    share of samples whose predicted option (compared by name) changes under at least one reordering
    disagreement softer version: share of pairs of orders (original and every variant) that predict different options

`*_reordered` are the same metrics on the reordered copies. `chance_*` is what a random readout gets on the same
samples (it depends on the number of options), to read the numbers against.

Results are grouped: "all", "choice" (more than 2 options) and "yes_no" (noul questions).
"""

from collections import defaultdict
from itertools import combinations

import torch

from part2.training.base import is_yes_no


def group_of(sample):
    return "yes_no" if is_yes_no(sample) else "choice"


# ---- on logits

def predictions(logits):
    return logits.argmax(-1)


def accuracy(logits, answers):
    return (predictions(logits) == answers).float().mean().item()


def reciprocal_ranks(logits, answers):
    correct = logits.gather(1, answers.view(-1, 1))
    return 1.0 / ((logits > correct).sum(-1) + 1)


def mrr(logits, answers):
    return reciprocal_ranks(logits, answers).mean().item()


def chance_mrr(n_options):
    return sum(1 / k for k in range(1, n_options + 1)) / n_options


def pad_stack(tensors):
    """Stack [rows, options] tensors with different numbers of options, padding with -inf."""
    width = max(t.shape[1] for t in tensors)
    return torch.cat([torch.nn.functional.pad(t, (0, width - t.shape[1]), value=float("-inf")) for t in tensors])


# ---- on samples and logits

def predicted_names(samples, logits):
    return [s["options"][p]["name"] for s, p in zip(samples, predictions(logits).tolist())]


def flip_stats(samples, logits, reordered, reordered_logits):
    """Per original sample: (flipped, share of disagreeing pairs of orders, number of variants, number of options)."""
    names = predicted_names(samples, logits)
    variant_names = defaultdict(list)
    for s, name in zip(reordered, predicted_names(reordered, reordered_logits)):
        variant_names[s["meta"]["reorder_of"]].append(name)

    stats = []
    for s, name in zip(samples, names):
        orders = [name] + variant_names[s["id"]]
        pairs = list(combinations(orders, 2))
        stats.append((any(other != name for other in orders[1:]),
                      sum(a != b for a, b in pairs) / len(pairs) if pairs else 0.0,
                      len(orders) - 1, len(s["options"])))
    return stats


def compute_metrics(samples, logits, reordered=None, reordered_logits=None):
    """{"all" | "choice" | "yes_no": {metric: value}} for samples (aligned with logits), and optionally their reorderings."""
    answers = torch.tensor([s["answer"] for s in samples])
    n_options = [len(s["options"]) for s in samples]
    labels = [group_of(s) for s in samples]
    has_reordered = reordered is not None
    if has_reordered:
        reordered_answers = torch.tensor([s["answer"] for s in reordered])
        flips = flip_stats(samples, logits, reordered, reordered_logits)

    results = {}
    for group in ("all", "choice", "yes_no"):
        rows = [i for i, label in enumerate(labels) if group == "all" or label == group]
        if not rows:
            continue
        ids = {samples[i]["id"] for i in rows}
        index = torch.tensor(rows)
        m = {"n": len(rows),
             "accuracy": accuracy(logits[index], answers[index]),
             "chance_accuracy": sum(1 / n_options[i] for i in rows) / len(rows)}
        if group == "choice":
            m["mrr"] = mrr(logits[index], answers[index])
            m["chance_mrr"] = sum(chance_mrr(n_options[i]) for i in rows) / len(rows)
        if has_reordered:
            rrows = torch.tensor([j for j, s in enumerate(reordered) if s["meta"]["reorder_of"] in ids])
            m["accuracy_reordered"] = accuracy(reordered_logits[rrows], reordered_answers[rrows])
            if group == "choice":
                m["mrr_reordered"] = mrr(reordered_logits[rrows], reordered_answers[rrows])
            group_flips = [flips[i] for i in rows]
            m["flip_rate"] = sum(f[0] for f in group_flips) / len(rows)
            m["disagreement"] = sum(f[1] for f in group_flips) / len(rows)
            m["chance_flip_rate"] = sum(1 - f[3] ** -f[2] for f in group_flips) / len(rows)
        results[group] = m
    return results


def flatten(results, prefix=""):
    """{"all": {"accuracy": x}, "choice": {"mrr": y}} -> {"<prefix>accuracy": x, "<prefix>choice/mrr": y}."""
    return {f"{prefix}{metric}" if group == "all" else f"{prefix}{group}/{metric}": value
            for group, metrics in results.items() for metric, value in metrics.items()}


# ---- running a readout

@torch.no_grad()
def collect_logits(readout, model, samples, batch_size=16):
    was_training = model.training
    model.eval()
    try:
        batches = [readout.option_logits(model, samples[i:i + batch_size]).float().cpu()
                   for i in range(0, len(samples), batch_size)]
    finally:
        model.train(was_training)
    return pad_stack(batches)


def evaluate(readout, model, samples, reordered=None, batch_size=16):
    """Metrics of a readout on `samples` and, for the flip rate, on their reordered copies."""
    logits = collect_logits(readout, model, samples, batch_size)
    reordered_logits = collect_logits(readout, model, reordered, batch_size) if reordered is not None else None
    return compute_metrics(samples, logits, reordered, reordered_logits)
