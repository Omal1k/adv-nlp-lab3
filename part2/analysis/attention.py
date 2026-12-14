"""Attention maps of a readout on one sample.

The readout runs its own forward pass; a forward hook on the model catches the attention weights of every layer
(the model must be loaded with attn_implementation="eager"). Weights are averaged over heads: [layers, T, T].
"""

from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, ListedColormap

from part2.training.r1_marker import R1MarkerReadout
from part2.training.r2_causal import R2CausalReadout
from part2.training.r3_yes_no import R3YesNoReadout


@dataclass
class Layout:
    """What the tokens of one packed sequence are. segment: 0 = query, k = option k (1..K), K+1 = summary token."""
    segment: list
    read: list            # position of the token whose hidden state / logits answer for option k
    names: list           # one label per segment value


def layout_of(readout, sample):
    """Segments of the sequence a readout builds for `sample`, from the readout's own encode()."""
    n_options = len(sample["options"])
    names = ["query"] + [f"opt {k + 1}" for k in range(n_options)]
    if isinstance(readout, R3YesNoReadout):
        _, segment, _, ends = readout.encode(sample)
        return Layout(segment, ends, names)
    if isinstance(readout, R1MarkerReadout):
        ids, n_query, ends = readout.encode(sample)
    elif isinstance(readout, R2CausalReadout):
        ids, ends = readout.encode(sample)
        n_query = ids.index(readout.box_start)
    else:
        raise ValueError(f"no layout for {type(readout).__name__}")
    segment, start = [0] * n_query, n_query
    for k, end in enumerate(ends, start=1):
        segment += [k] * (end + 1 - start)
        start = end + 1
    if isinstance(readout, R2CausalReadout):
        segment += [n_options + 1]
        names = names + ["summary"]
    return Layout(segment, ends, names)


@contextmanager
def capture(model):
    """Collects the input kwargs and the per-layer attention of the forward passes made inside the block."""
    config = model.get_base_model().config
    store = {}
    config.output_attentions = True
    handle = model.register_forward_hook(lambda m, args, kwargs, out: store.update(attentions=out.attentions), with_kwargs=True)
    try:
        yield store
    finally:
        handle.remove()
        config.output_attentions = False


@torch.no_grad()
def attention_of(model, readout, sample):
    """(attention [layers, T, T] averaged over heads, Layout) for one sample."""
    with capture(model) as store:
        readout.option_logits(model, [sample])
    attention = torch.stack([a[0].float().mean(0) for a in store["attentions"]]).cpu().numpy()
    layout = layout_of(readout, sample)
    assert attention.shape[-1] == len(layout.segment), "the layout does not match the sequence the model saw"
    return attention, layout


def attention_mass(attention, layout):
    """Where the answer tokens look, per layer: share of their attention on the query, their own option, other options.

    Averaged over the options of the sample. Returns {"query": [layers], "own option": [...], "other options": [...]}.
    """
    segment = np.array(layout.segment)
    n_options = len(layout.read)
    mass = {"query": [], "own option": [], "other options": []}
    for layer in attention:
        rows = []
        for k, position in enumerate(layout.read, start=1):
            row = layer[position]
            rows.append((row[segment == 0].sum(), row[segment == k].sum(),
                         row[(segment >= 1) & (segment <= n_options) & (segment != k)].sum()))
        for name, value in zip(mass, np.mean(rows, axis=0)):
            mass[name].append(float(value))
    return mass


def plot_attention_maps(maps, layers, answer=None, vmin=1e-3):
    """maps: {readout name: (attention, layout)}. One row per readout, one column per layer, log colour scale.

    Lines separate the segments; zero (masked) cells are white. `answer` marks the correct option on the axis.
    """
    fig, axes = plt.subplots(len(maps), len(layers), figsize=(5.2 * len(layers), 5.2 * len(maps)), squeeze=False)
    cmap = ListedColormap(plt.get_cmap("magma_r")(np.linspace(0, 1, 256))).with_extremes(under="white")
    for row, (name, (attention, layout)) in enumerate(maps.items()):
        segment = np.array(layout.segment)
        bounds = [0] + [i for i in range(1, len(segment)) if segment[i] != segment[i - 1]] + [len(segment)]
        centers = [(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:])]
        labels = [layout.names[segment[a]] + (" *" if answer is not None and segment[a] == answer + 1 else "")
                  for a in bounds[:-1]]
        for col, layer in enumerate(layers):
            ax = axes[row, col]
            image = ax.imshow(attention[layer], cmap=cmap, norm=LogNorm(vmin=vmin, vmax=1.0), interpolation="nearest")
            for b in bounds[1:-1]:
                ax.axhline(b - 0.5, color="steelblue", lw=0.4)
                ax.axvline(b - 0.5, color="steelblue", lw=0.4)
            ax.set_xticks(centers, labels, rotation=90, fontsize=6)
            ax.set_yticks(centers, labels, fontsize=6)
            ax.set_title(f"{name}, layer {layer}")
        fig.colorbar(image, ax=axes[row].tolist(), shrink=0.7, label="attention (head mean)")
    return fig


def plot_attention_mass(masses):
    """masses: {readout name: attention_mass(...)}. Stacked area over layers, one panel per readout."""
    fig, axes = plt.subplots(1, len(masses), figsize=(4.6 * len(masses), 3.4), sharey=True, squeeze=False)
    for ax, (name, mass) in zip(axes[0], masses.items()):
        ax.stackplot(range(len(mass["query"])), *mass.values(), labels=list(mass), colors=["#4c78a8", "#f58518", "#b0b0b0"])
        ax.set_title(name)
        ax.set_xlabel("layer")
        ax.set_xlim(0, len(mass["query"]) - 1)
    axes[0, 0].set_ylabel("share of the answer token's attention")
    axes[0, -1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
