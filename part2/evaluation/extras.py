"""Extra analyses of the readouts, from the saved scores (CPU only).

    python -m part2.evaluation.extras        # reads results/part2/eval/* and results/part2/eval_mps/*

    position bias    BANKING77 test (3,080 queries): share of answers at each of the 8 positions, accuracy by the
                     position of the gold option
    intervals        paired bootstrap (2,000 resamples of the queries) of every ECE change (after - before the
                     temperature) and of the flip-rate differences between readouts
    risk-coverage    answer only the most confident share c of the queries: accuracy at c = 50% and 80%, and the
                     area under the risk-coverage curve (AURC, mean error over all c; lower is better)
    teacher          Typed Decisions test: the gold answers come from averaged teacher probabilities. Distance of
                     the readout's distribution from them: KL(teacher || readout) and the Brier score, next to the
                     uniform distribution as a baseline
    shuffle          flip rate under a random reordering that also moves the answer (variant 2 of the saved
                     reorderings), next to the reversal. Original and shuffled scores come from the same device

Writes results/part2/extras.json, results/part2/extras.md, plots/position_bias.png and plots/risk_coverage.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from part2.data import TypedDecisions
from part2.evaluation.calibration import confidence_and_correct, ece
from part2.evaluation.report import NAMES, ScoredSet, evaluate_run, kind_of, load_runs

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVAL_DIR = Path("results/part2/eval")
SHUFFLE_DIR = Path("results/part2/eval_mps")
OUT_DIR = Path("results/part2")
BOOTSTRAP = 2000
TEST_SETS = (("seen", "banking77_test_seen"), ("heldout", "banking77_test_unseen"), ("uareviews", "uareviews_test"))


def label(run):
    readout, _, tag = run.partition("-")
    return NAMES[readout] + (f", {tag}" if tag else "")


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def bootstrap(statistic, n, seed=0, resamples=BOOTSTRAP):
    """95% percentile interval of statistic(indices) over resamples of n items with replacement."""
    rng = np.random.default_rng(seed)
    return interval([statistic(rng.integers(0, n, n)) for _ in range(resamples)])


def position_bias(sets):
    """Share of answers at each position and accuracy by gold position, over seen and held-out test queries."""
    predicted, gold = [], []
    for key in ("banking77_test_seen", "banking77_test_unseen"):
        s = sets[key]
        predicted.append(s.log_probs().argmax(-1))
        gold.append(s.answers)
    predicted, gold = np.concatenate(predicted), np.concatenate(gold)
    k = int(gold.max()) + 1
    accuracy = [float(np.mean(predicted[gold == p] == p)) for p in range(k)]
    share = np.bincount(predicted, minlength=k) / len(predicted)
    return {"answer_share": share.tolist(), "accuracy_by_gold_position": accuracy,
            "n_by_gold_position": np.bincount(gold, minlength=k).tolist(),
            "max_minus_min_accuracy": max(accuracy) - min(accuracy)}


def ece_changes(sets, temps, seed=0):
    """ECE after - before the temperature on each test set, with a paired bootstrap interval."""
    out = {}
    for name, key in TEST_SETS:
        s = sets[key]
        before = confidence_and_correct(s.log_probs(), s.answers)
        after = confidence_and_correct(s.log_probs(temps["choice"], temps["noul"]), s.answers)
        change = lambda i: ece(after[0][i], after[1][i]) - ece(before[0][i], before[1][i])
        out[name] = {"before": ece(*before), "after": ece(*after),
                     "change": change(np.arange(len(s.answers))), "interval": bootstrap(change, len(s.answers), seed)}
    return out


def risk_coverage(confidence, correct, coverages=np.linspace(0.01, 1.0, 100)):
    """Accuracy on the most confident share c of the items, for every c in coverages."""
    order = np.argsort(-confidence, kind="stable")
    hits = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    return np.array([hits[max(int(round(c * len(order))), 1) - 1] for c in coverages])


def selective(sets, temps):
    out = {}
    for name, key in TEST_SETS:
        s = sets[key]
        confidence, correct = confidence_and_correct(s.log_probs(temps["choice"], temps["noul"]), s.answers)
        curve = risk_coverage(confidence, correct.astype(float))
        out[name] = {"accuracy_at_50": float(curve[49]), "accuracy_at_80": float(curve[79]),
                     "accuracy_at_100": float(curve[99]), "aurc": float(np.mean(1 - curve)), "curve": curve.tolist()}
    return out


def teacher_probabilities(samples):
    """{sample id: teacher probabilities in the order of its options}."""
    return {s["id"]: np.array([s["meta"]["probabilities"][o["name"]] for o in s["options"]]) for s in samples}


def teacher_agreement(s, temps, teacher):
    """KL(teacher || readout) and Brier score on the Typed Decisions test, Choices and Nouls, before and after T."""
    out = {}
    for question_type, name in (("choice", "choice"), ("yes_no", "noul")):
        rows = s.rows(question_type)
        target = [teacher[s.ids[r]] for r in rows]
        result = {}
        for when, (tc, tn) in (("before", (1.0, 1.0)), ("after", (temps["choice"], temps["noul"]))):
            log_p = s.log_probs(tc, tn, rows)
            kl, brier = [], []
            for row, t in enumerate(target):
                q = log_p[row, :len(t)]
                kl.append(float(np.sum(t * (np.log(np.clip(t, 1e-12, None)) - q))))
                brier.append(float(np.sum((t - np.exp(q)) ** 2)))
            result[when] = {"kl": float(np.mean(kl)), "brier": float(np.mean(brier))}
        uniform_kl = [float(np.sum(t * np.log(np.clip(t, 1e-12, None) * len(t)))) for t in target]
        uniform_brier = [float(np.sum((t - 1 / len(t)) ** 2)) for t in target]
        result["uniform"] = {"kl": float(np.mean(uniform_kl)), "brier": float(np.mean(uniform_brier))}
        out[name] = result
    return out


def flips(original, other, suffix):
    """[n] True where the predicted option name changes between the original and the reordered queries."""
    assert [i + suffix for i in original.ids] == other.ids, "the reordered set does not follow the original"
    return np.array(original.predicted_names()) != np.array(other.predicted_names())


def flip_vectors(sets, shuffled_sets):
    out = {"reversed": np.concatenate([flips(sets[k], sets[f"{k}_reversed"], "~r0")
                                       for k in ("banking77_test_seen", "banking77_test_unseen")])}
    if shuffled_sets is not None:
        out["shuffled"] = np.concatenate([flips(shuffled_sets[k], shuffled_sets[f"{k}_shuffled"], "~r2")
                                          for k in ("banking77_test_seen", "banking77_test_unseen")])
    return out


def flip_summary(vectors, seed=0):
    out = {}
    for run, by_order in vectors.items():
        out[run] = {order: {"rate": float(v.mean()), "flips": int(v.sum()),
                            "interval": bootstrap(lambda i, v=v: float(v[i].mean()), len(v), seed)}
                    for order, v in by_order.items()}
    return out


def flip_difference(a, b, seed=0):
    """Paired difference of two flip rates over the same queries, with a bootstrap interval."""
    return {"difference": float(a.mean() - b.mean()),
            "interval": bootstrap(lambda i: float(a[i].mean() - b[i].mean()), len(a), seed)}


def plot_position_bias(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for run, r in results.items():
        if not run.endswith("seed4321"):
            positions = np.arange(1, len(r["position_bias"]["answer_share"]) + 1)
            axes[0].plot(positions, r["position_bias"]["answer_share"], marker="o", label=label(run))
            axes[1].plot(positions, r["position_bias"]["accuracy_by_gold_position"], marker="o", label=label(run))
    axes[0].axhline(1 / 8, color="grey", ls="--", lw=1)
    axes[0].set(title="Share of answers at each position", xlabel="position of the chosen option (A-H)")
    axes[1].set(title="Accuracy by position of the gold option", xlabel="position of the gold option (A-H)")
    axes[1].legend(fontsize=8)
    fig.suptitle("BANKING77 test, 3,080 queries, seed 1234")
    fig.tight_layout()
    return fig


def plot_risk_coverage(results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    coverage = np.linspace(0.01, 1.0, 100)
    for ax, (name, _) in zip(axes, TEST_SETS):
        for run, r in results.items():
            if not run.endswith("seed4321"):
                ax.plot(coverage, r["selective"][name]["curve"], label=label(run))
        ax.set(title={"seen": "Seen intents", "heldout": "Held-out intents", "uareviews": "UAReviews"}[name],
               xlabel="coverage (most confident share answered)")
    axes[0].set_ylabel("accuracy on the answered share")
    axes[0].legend(fontsize=8)
    fig.suptitle("Risk-coverage after the temperature, seed 1234")
    fig.tight_layout()
    return fig


def pct(x):
    return f"{100 * x:.1f}"


def markdown(results, flip_table, differences):
    lines = ["# Part 2: extra analyses", "",
             "From the saved scores (`python -m part2.evaluation.extras`). Intervals: 95% paired bootstrap over the "
             f"queries, {BOOTSTRAP} resamples.", "",
             "## Position bias (BANKING77 test, 3,080 queries)", "",
             "| run | share of answers at A ... H, % | accuracy by gold position A ... H, % | max - min, points |",
             "|---|---|---|---|"]
    for run, r in results.items():
        b = r["position_bias"]
        lines.append(f"| {label(run)} | {' / '.join(pct(x) for x in b['answer_share'])} | "
                     f"{' / '.join(pct(x) for x in b['accuracy_by_gold_position'])} | "
                     f"{pct(b['max_minus_min_accuracy'])} |")
    lines += ["", "Uniform share: 12.5% per position. About 385 queries have their gold option at each position.", "",
              "## Flip rate: reversal against a random reordering", "",
              "| run | reversed, % (95% CI) | shuffled, % (95% CI) |", "|---|---|---|"]
    for run, by_order in flip_table.items():
        cells = [f"{pct(o['rate'])} [{pct(o['interval'][0])}, {pct(o['interval'][1])}] ({o['flips']})"
                 if (o := by_order.get(order)) else "-" for order in ("reversed", "shuffled")]
        lines.append(f"| {label(run)} | {cells[0]} | {cells[1]} |")
    lines += ["", "In brackets the number of flipped queries. The reversal scores come from the T4 run, the shuffled "
              "ones (and their own original-order scores) from an Apple M1 Pro (MPS, fp16).", ""]
    for name, d in differences.items():
        lines.append(f"- {name}: {100 * d['difference']:+.2f} points "
                     f"[{100 * d['interval'][0]:+.2f}, {100 * d['interval'][1]:+.2f}]")
    lines += ["", "## ECE change from the temperature, with intervals", "",
              "| run | seen | held-out | UAReviews |", "|---|---|---|---|"]
    for run, r in results.items():
        cells = [f"{c['before']:.3f} → {c['after']:.3f} ({c['change']:+.3f} [{c['interval'][0]:+.3f}, "
                 f"{c['interval'][1]:+.3f}])" for c in (r["ece_change"][n] for n, _ in TEST_SETS)]
        lines.append(f"| {label(run)} | " + " | ".join(cells) + " |")
    lines += ["", "An interval that excludes 0 means the temperature changed the calibration error for sure.", "",
              "## Selective answering (after the temperature)", "",
              "| run | seen: acc @50% / @80% / all, AURC | held-out | UAReviews |", "|---|---|---|---|"]
    for run, r in results.items():
        cells = [f"{pct(s['accuracy_at_50'])} / {pct(s['accuracy_at_80'])} / {pct(s['accuracy_at_100'])}, "
                 f"{s['aurc']:.3f}" for s in (r["selective"][n] for n, _ in TEST_SETS)]
        lines.append(f"| {label(run)} | " + " | ".join(cells) + " |")
    lines += ["", "acc @c: accuracy on the share c of the queries the readout is most confident about.", "",
              "## Agreement with the teacher's probabilities (Typed Decisions test)", "",
              "| run | Choice KL before → after | Choice Brier after | Noul KL before → after | Noul Brier after |",
              "|---|---|---|---|---|"]
    uniform = None
    for run, r in results.items():
        t = r["teacher"]
        uniform = t
        lines.append(f"| {label(run)} | {t['choice']['before']['kl']:.3f} → {t['choice']['after']['kl']:.3f} | "
                     f"{t['choice']['after']['brier']:.3f} | {t['noul']['before']['kl']:.3f} → "
                     f"{t['noul']['after']['kl']:.3f} | {t['noul']['after']['brier']:.3f} |")
    if uniform:
        lines.append(f"| uniform distribution | {uniform['choice']['uniform']['kl']:.3f} | "
                     f"{uniform['choice']['uniform']['brier']:.3f} | {uniform['noul']['uniform']['kl']:.3f} | "
                     f"{uniform['noul']['uniform']['brier']:.3f} |")
    lines += ["", "KL(teacher || readout) in nats, 600 Choices and 600 Nouls; lower is closer to the teacher.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", default=str(EVAL_DIR))
    parser.add_argument("--shuffle-dir", default=str(SHUFFLE_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.eval_dir)
    shuffle_runs = load_runs(args.shuffle_dir) if Path(args.shuffle_dir).exists() else {}
    teacher = teacher_probabilities(TypedDecisions().load("test"))
    order = sorted(runs, key=lambda run: (runs[run][0]["readout"], run))

    results, vectors = {}, {}
    for run in order:
        result, sets = evaluate_run(*runs[run])
        shuffled_sets = None
        if run in shuffle_runs:
            kind = kind_of(runs[run][0]["readout"])
            shuffled_sets = {k: ScoredSet(v, kind) for k, v in shuffle_runs[run][1].items()}
        vectors[run] = flip_vectors(sets, shuffled_sets)
        results[run] = {
            "position_bias": position_bias(sets),
            "ece_change": ece_changes(sets, result["temperature"]),
            "selective": selective(sets, result["temperature"]),
            "teacher": teacher_agreement(sets["typed_decisions_test"], result["temperature"], teacher),
        }
        print(f"{run}: done", flush=True)

    flip_table = flip_summary(vectors)
    differences = {}
    pairs = (("R1 - R2, reversed", "r1_marker-seed1234", "r2_causal-seed1234", "reversed"),
             ("R1 - R2, shuffled", "r1_marker-seed1234", "r2_causal-seed1234", "shuffled"))
    for name, a, b, kind in pairs:
        if kind in vectors.get(a, {}) and kind in vectors.get(b, {}):
            differences[name] = flip_difference(vectors[a][kind], vectors[b][kind])
    (out_dir / "extras.json").write_text(json.dumps(
        {"runs": results, "flip_rate": flip_table, "flip_differences": differences}, indent=1))
    (out_dir / "extras.md").write_text(markdown(results, flip_table, differences))
    plot_position_bias(results).savefig(out_dir / "plots" / "position_bias.png", dpi=130)
    plot_risk_coverage(results).savefig(out_dir / "plots" / "risk_coverage.png", dpi=130)
    print((out_dir / "extras.md").read_text())


if __name__ == "__main__":
    main()
