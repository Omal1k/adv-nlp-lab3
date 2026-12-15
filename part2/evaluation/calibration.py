"""Probabilities of a readout from its raw scores, temperature scaling, expected calibration error.

Everything works on numpy arrays of raw scores as the readouts return them ([n, max options], -inf where a sample
has fewer options), so a temperature is fitted and applied without the model.

How a temperature T enters (assignment, Part 2 step 3):
    R0-R2 ("softmax")   p = softmax(z / T)                              z: option logits
    R3    ("yes_no")    p_k = sigmoid(z_k / T),  pi_k = p_k / sum_j p_j  z_k = z_yes - z_no of the question of option k
    R3 on a Noul        p_yes = sigmoid(z_yes / T), read without renormalisation (one question: the one about "yes")

One temperature per readout and question type: Choices are fitted on the BANKING77 validation items, Nouls on the
Typed Decisions validation Nouls. T is found by minimising the mean negative log-likelihood of the gold option over
log T (a grid, then golden-section refinement around the best grid point).
"""

import numpy as np

N_BINS = 15
LOG_T_RANGE = (-4.0, 4.0)  # T in [0.018, 55]


def _log_softmax(x):
    x = np.where(np.isfinite(x), x, -np.inf)
    top = np.max(x, axis=-1, keepdims=True)
    shifted = x - top
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _log_sigmoid(x):
    return -np.logaddexp(0.0, -x)


def log_probabilities(z, kind, temperature=1.0, noul_yes_index=None):
    """[n, options] log-probabilities of the options, -inf for missing options.

    kind: "softmax" (R0-R2) or "yes_no" (R3). For R3 on Nouls give noul_yes_index ([n], the column of the "yes"
    option): the distribution is then (p_yes, 1 - p_yes) with p_yes = sigmoid(z_yes / T), no renormalisation.
    """
    z = np.asarray(z, dtype=np.float64) / temperature
    valid = np.isfinite(z)
    if kind == "softmax":
        return _log_softmax(z)
    if kind != "yes_no":
        raise ValueError(kind)
    if noul_yes_index is not None:
        rows = np.arange(len(z))
        z_yes = z[rows, noul_yes_index]
        out = np.full(z.shape, -np.inf)
        out[rows, noul_yes_index] = _log_sigmoid(z_yes)
        out[rows, 1 - noul_yes_index] = _log_sigmoid(-z_yes)
        return out
    log_p = np.where(valid, _log_sigmoid(np.where(valid, z, 0.0)), -np.inf)
    return log_p - np.logaddexp.reduce(log_p, axis=-1, keepdims=True)


def nll(z, answers, kind, temperature=1.0, noul_yes_index=None):
    """Mean negative log-likelihood of the gold options."""
    log_p = log_probabilities(z, kind, temperature, noul_yes_index)
    return float(-np.mean(log_p[np.arange(len(answers)), answers]))


def fit_temperature(z, answers, kind, noul_yes_index=None, grid=401, iterations=60):
    """The T > 0 that minimises the NLL of the gold options."""
    answers = np.asarray(answers)
    loss = lambda log_t: nll(z, answers, kind, float(np.exp(log_t)), noul_yes_index)
    log_ts = np.linspace(*LOG_T_RANGE, grid)
    best = int(np.argmin([loss(t) for t in log_ts]))
    lo, hi = log_ts[max(best - 1, 0)], log_ts[min(best + 1, grid - 1)]
    ratio = (np.sqrt(5) - 1) / 2
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fa, fb = loss(a), loss(b)
    for _ in range(iterations):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = loss(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = loss(b)
    return float(np.exp((lo + hi) / 2))


def confidence_and_correct(log_p, answers):
    """Confidence of the predicted option (its probability) and whether it is the gold one."""
    p = np.exp(log_p)
    prediction = p.argmax(-1)
    return p.max(-1), prediction == np.asarray(answers)


def reliability_bins(confidence, correct, n_bins=N_BINS):
    """Per equal-width bin of the confidence: (count, mean confidence, accuracy); empty bins have count 0."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(index, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        mean_confidence = np.bincount(index, weights=confidence, minlength=n_bins) / count
        accuracy = np.bincount(index, weights=correct.astype(float), minlength=n_bins) / count
    return count, mean_confidence, accuracy


def ece(confidence, correct, n_bins=N_BINS):
    """Expected calibration error: sum over bins of |bin| / n * |accuracy - mean confidence|."""
    count, mean_confidence, accuracy = reliability_bins(confidence, correct, n_bins)
    used = count > 0
    return float(np.sum(count[used] / count.sum() * np.abs(accuracy[used] - mean_confidence[used])))


def plot_reliability(panels, n_bins=N_BINS, title=None):
    """panels: {panel title: {curve label: (confidence, correct)}}. One reliability diagram per panel."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), squeeze=False)
    for ax, (name, curves) in zip(axes[0], panels.items()):
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        for label, (confidence, correct) in curves.items():
            count, mean_confidence, accuracy = reliability_bins(confidence, correct, n_bins)
            used = count > 0
            ax.plot(mean_confidence[used], accuracy[used], marker="o", ms=3,
                    label=f"{label} (ECE {ece(confidence, correct, n_bins):.3f})")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("confidence (bin mean)")
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=8, loc="upper left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("accuracy in the bin")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
