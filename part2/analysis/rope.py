"""How the distance between the query and the options (RoPE) affects the answer.

RoPE makes attention depend on the difference of position ids. We move the options away from the query by adding
`gap` to the position ids of every option token (R1) or every question token (R3), with the tokens and the attention
mask untouched. gap = 0 is the normal run. The other readouts do not pass position ids, so they are not supported.

Two views:
    gap_sweep                 accuracy, probability of the correct option and share of changed predictions vs the gap
    accuracy_by_gold_position accuracy by where the correct option sits (R1: later options are farther from the
                              query; R3: every question starts at the same distance)
"""

from contextlib import contextmanager

import numpy as np
import torch
import matplotlib.pyplot as plt

from part2.training.r1_marker import R1MarkerReadout
from part2.training.r3_yes_no import R3YesNoReadout


def query_length(readout, sample):
    """Number of query tokens: the position id where the options start."""
    if isinstance(readout, R1MarkerReadout):
        return readout.encode(sample)[1]
    if isinstance(readout, R3YesNoReadout):
        return readout.encode(sample)[1].index(1)
    raise ValueError(f"{type(readout).__name__} does not pass position ids")


@contextmanager
def shift_options(model, query_lengths, gap):
    """Inside the block, tokens with position id >= the query length of their row get `gap` added to it."""
    starts = torch.tensor(query_lengths).view(-1, 1)

    def hook(module, args, kwargs):
        position_ids = kwargs["position_ids"]
        kwargs["position_ids"] = torch.where(position_ids >= starts.to(position_ids.device), position_ids + gap, position_ids)
        return args, kwargs

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def probabilities_at_gap(model, readout, samples, gap, batch_size=8):
    """[len(samples), max options] probabilities with the options `gap` positions farther from the query."""
    out = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        with shift_options(model, [query_length(readout, s) for s in batch], gap):
            out.append(readout.probabilities(model, batch).float().cpu())
    width = max(p.shape[1] for p in out)
    return torch.cat([torch.nn.functional.pad(p, (0, width - p.shape[1])) for p in out])


def gap_sweep(model, readout, samples, gaps, batch_size=8):
    """{gap: {"accuracy", "gold_probability", "changed"}} with per-sample arrays; `changed` is against gap 0."""
    answers = np.array([s["answer"] for s in samples])
    results, base = {}, None
    for gap in sorted(set(gaps) | {0}):
        probs = probabilities_at_gap(model, readout, samples, gap, batch_size).numpy()
        pred = probs.argmax(-1)
        base = pred if gap == 0 else base
        results[gap] = {"accuracy": (pred == answers).astype(float),
                        "gold_probability": probs[np.arange(len(samples)), answers],
                        "changed": (pred != base).astype(float), "prediction": pred}
    return results


def accuracy_by_gold_position(prediction, samples):
    """{position of the correct option: (accuracy, n)}."""
    answers = np.array([s["answer"] for s in samples])
    return {int(k): (float((prediction[answers == k] == k).mean()), int((answers == k).sum()))
            for k in sorted(set(answers))}


def _mean_and_error(values):
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0


def plot_gap_sweep(sweeps, chance=None):
    """sweeps: {readout name: gap_sweep(...)}. Mean +- standard error over samples, gap on a symmetric-log axis."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for name, sweep in sweeps.items():
        gaps = sorted(sweep)
        for ax, key in zip(axes, ("accuracy", "gold_probability", "changed")):
            stats = np.array([_mean_and_error(sweep[g][key]) for g in gaps])
            ax.errorbar(gaps, stats[:, 0], yerr=stats[:, 1], marker="o", capsize=2, label=name)
    for ax, title in zip(axes, ("accuracy", "probability of the correct option", "predictions changed vs gap 0")):
        ax.set_xscale("symlog", linthresh=8)
        ax.set_xlabel("extra distance between query and options (positions)")
        ax.set_title(title)
    if chance is not None:
        axes[0].axhline(chance, color="grey", ls="--", lw=0.8, label="chance")
    axes[0].legend()
    fig.tight_layout()
    return fig


def plot_gold_position(by_position):
    """by_position: {readout name: accuracy_by_gold_position(...)}."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, stats in by_position.items():
        ax.plot([k + 1 for k in stats], [v[0] for v in stats.values()], marker="o", label=name)
    ax.set_xlabel("position of the correct option (1 = right after the query)")
    ax.set_ylabel("accuracy")
    ax.legend()
    fig.tight_layout()
    return fig

def plot_gap_story(sweeps, chance=None):
    """Two small panels with an evenly spaced gap axis.
    Left: accuracy (flat). Right: probability of the correct option (where the models differ)."""
    colors = {"r1_marker": "#3b6ea5", "r3_yes_no": "#e07b39"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, sweep in sweeps.items():
        gaps = sorted(sweep)
        x = range(len(gaps))
        for ax, key in zip(axes, ("accuracy", "gold_probability")):
            mean = np.array([sweep[g][key].mean() for g in gaps])
            se = np.array([_mean_and_error(sweep[g][key])[1] for g in gaps])
            ax.plot(x, mean, marker="o", color=colors.get(name), label=name)
            ax.fill_between(x, mean - se, mean + se, color=colors.get(name), alpha=0.15, lw=0)
            ax.annotate(f"{mean[-1]:.2f}", (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=colors.get(name), fontsize=9)
    for ax, title in zip(axes, ("Accuracy: unchanged", "Confidence in the correct option: drops")):
        ax.set_xticks(range(len(gaps)))
        ax.set_xticklabels(gaps)
        ax.set_xlabel("positions inserted between query and options")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.3, len(gaps) - 0.4)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("mean P(correct option)")
    if chance is not None:
        axes[0].axhline(chance, color="grey", ls="--", lw=0.8)
        axes[0].text(0, chance + 0.02, "chance", color="grey", fontsize=8)
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    return fig


def plot_gold_position_story(sweeps, samples):
    """Accuracy at gap 0 for the correct option in the first vs the second half of the list, with the error bar.
    Only two bars per model, so the noise of 8 tiny groups is gone."""
    answers = np.array([s["answer"] for s in samples])
    n_options = np.array([len(s["options"]) if "options" in s else answers.max() + 1 for s in samples])
    early = answers < n_options / 2
    colors = {"r1_marker": "#3b6ea5", "r3_yes_no": "#e07b39"}
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    width = 0.36
    for i, (name, sweep) in enumerate(sweeps.items()):
        correct = sweep[0]["accuracy"]
        for j, mask in enumerate((early, ~early)):
            mean, se = _mean_and_error(correct[mask])
            ax.bar(j + (i - 0.5) * width, mean, width, yerr=se, capsize=3, color=colors.get(name),
                   label=name if j == 0 else None)
            ax.text(j + (i - 0.5) * width, 0.905, f"n={int(mask.sum())}", ha="center", fontsize=7, color="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["correct option in\nfirst half", "correct option in\nsecond half"])
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("accuracy")
    ax.set_title("Position of the correct option barely matters", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.tight_layout()
    return fig

COLORS = {"r1_marker": "#3b6ea5", "r3_yes_no": "#e07b39"}


def plot_gap_story(sweeps, chance=None):
    """Two small panels with an evenly spaced gap axis.
    Left: accuracy (flat). Right: probability of the correct option (where the models differ)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, sweep in sweeps.items():
        gaps = sorted(sweep)
        x = range(len(gaps))
        for ax, key in zip(axes, ("accuracy", "gold_probability")):
            mean = np.array([sweep[g][key].mean() for g in gaps])
            se = np.array([_mean_and_error(sweep[g][key])[1] for g in gaps])
            ax.plot(x, mean, marker="o", color=COLORS.get(name), label=name)
            ax.fill_between(x, mean - se, mean + se, color=COLORS.get(name), alpha=0.15, lw=0)
            ax.annotate(f"{mean[-1]:.2f}", (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=COLORS.get(name), fontsize=9)
    for ax, title in zip(axes, ("Accuracy: unchanged", "Confidence in the correct option: drops")):
        ax.set_xticks(range(len(gaps)))
        ax.set_xticklabels(gaps)
        ax.set_xlabel("positions inserted between query and options")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.3, len(gaps) - 0.4)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("mean P(correct option)")
    if chance is not None:
        axes[0].axhline(chance, color="grey", ls="--", lw=0.8)
        axes[0].text(0, chance + 0.02, "chance", color="grey", fontsize=8)
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    return fig


def plot_gold_position_story(sweeps, samples):
    """Accuracy at gap 0 for the correct option in the first vs the second half of the list."""
    answers = np.array([s["answer"] for s in samples])
    n_options = np.array([len(s["options"]) if "options" in s else answers.max() + 1 for s in samples])
    early = answers < n_options / 2
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    width = 0.36
    for i, (name, sweep) in enumerate(sweeps.items()):
        correct = sweep[0]["accuracy"]
        for j, mask in enumerate((early, ~early)):
            mean, se = _mean_and_error(correct[mask])
            ax.bar(j + (i - 0.5) * width, mean, width, yerr=se, capsize=3, color=COLORS.get(name),
                   label=name if j == 0 else None)
            ax.text(j + (i - 0.5) * width, 0.905, f"n={int(mask.sum())}", ha="center", fontsize=7, color="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["correct option in\nfirst half", "correct option in\nsecond half"])
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("accuracy")
    ax.set_title("Position of the correct option", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.tight_layout()
    return fig
