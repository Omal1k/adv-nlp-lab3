"""Part 2, step 5: the readout table, from the scores saved by part2.evaluation.collect (CPU only).

    python -m part2.evaluation.report                      # reads results/part2/eval/*, writes results/part2/report.*

Per run:
    temperatures   T_choice fitted on the BANKING77 validation items, T_noul on the Typed Decisions validation Nouls
                   (minimum NLL, see calibration.py); Typed Decisions Choices and UAReviews use T_choice
    accuracy       BANKING77 test, seen intents (2,400) and held-out intents (680), with a 95% normal interval;
                   the drop seen - held-out, also relative to the drop of the untrained R0
    agreement      Typed Decisions test, Choices and Nouls separately: the predicted option is the gold label
    UAReviews      accuracy on the 1,737 test rows next to the share of the majority class
    ECE            15 equal-width bins, before (T = 1) and after the temperature: seen, held-out, UAReviews
    flip rate      share of the 3,080 BANKING77 test queries whose predicted option (compared by name) changes when
                   the options are reversed
    prefill        tokens per decision: mean length of the sequence the model reads (R3: the packed sequence)
    parameters     trainable: LoRA + head
    letter mass    R0 only: probability mass of the full next-token softmax on the K candidate tokens

Writes results/part2/report.json, results/part2/report.md and results/part2/plots/reliability_<run>.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from part2.evaluation.calibration import (confidence_and_correct, ece, fit_temperature, log_probabilities, nll,
                                          plot_reliability)

EVAL_DIR = Path("results/part2/eval")
OUT_DIR = Path("results/part2")
NAMES = {"r0_letters": "R0 letters", "r1_marker": "R1 markers", "r2_causal": "R2 pointer", "r3_yes_no": "R3 yes/no"}


def kind_of(readout):
    return "yes_no" if readout == "r3_yes_no" else "softmax"


def load_runs(eval_dir=EVAL_DIR):
    runs = {}
    for meta_file in sorted(Path(eval_dir).glob("*/meta.json")):
        meta = json.loads(meta_file.read_text())
        outputs = torch.load(meta_file.parent / "outputs.pt", weights_only=True)
        runs[meta["run"]] = (meta, outputs)
    return runs


class ScoredSet:
    """One evaluation set of one run, as numpy arrays."""

    def __init__(self, data, kind):
        self.kind = kind
        self.z = data["logits"].double().numpy()
        self.answers = np.array(data["answers"])
        self.types = np.array(data["types"])
        self.names = data["names"]
        self.ids = data["ids"]
        self.prefill = np.array(data["prefill"])
        self.letter_mass = np.array(data["letter_mass"]) if "letter_mass" in data else None
        self.yes_index = np.array([n.index("yes") if "yes" in n else 0 for n in self.names])

    def rows(self, question_type=None):
        if question_type is None:
            return np.arange(len(self.answers))
        return np.flatnonzero(self.types == question_type)

    def log_probs(self, t_choice=1.0, t_noul=1.0, rows=None):
        """[len(rows), options] log-probabilities, each row with the temperature of its question type."""
        rows = self.rows() if rows is None else rows
        out = np.full((len(rows), self.z.shape[1]), -np.inf)
        for question_type, t in (("choice", t_choice), ("yes_no", t_noul)):
            mine = np.flatnonzero(self.types[rows] == question_type)
            if not len(mine):
                continue
            z = self.z[rows[mine]]
            yes = self.yes_index[rows[mine]] if (question_type == "yes_no" and self.kind == "yes_no") else None
            out[mine] = log_probabilities(z, self.kind, t, noul_yes_index=yes)
        return out

    def predicted_names(self, rows=None):
        rows = self.rows() if rows is None else rows
        prediction = self.log_probs(rows=rows).argmax(-1)
        return [self.names[r][p] for r, p in zip(rows, prediction)]


def accuracy_with_interval(correct):
    p = float(np.mean(correct))
    half = 1.96 * np.sqrt(p * (1 - p) / len(correct))
    return {"value": p, "low": p - half, "high": p + half, "n": int(len(correct))}


def majority_share(scored):
    """Share of the most frequent gold label (by name): the accuracy of always answering it."""
    labels = [names[a] for names, a in zip(scored.names, scored.answers)]
    return max(labels.count(label) for label in set(labels)) / len(labels)


def fit_temperatures(sets, kind):
    val = sets["banking77_val"]
    t_choice = fit_temperature(val.z, val.answers, kind)
    noul = sets["typed_decisions_val"]
    rows = noul.rows("yes_no")
    yes = noul.yes_index[rows] if kind == "yes_no" else None
    t_noul = fit_temperature(noul.z[rows], noul.answers[rows], kind, noul_yes_index=yes)
    return {
        "choice": t_choice, "noul": t_noul,
        "val_nll_choice": {"before": nll(val.z, val.answers, kind), "after": nll(val.z, val.answers, kind, t_choice)},
        "val_nll_noul": {"before": nll(noul.z[rows], noul.answers[rows], kind, 1.0, yes),
                         "after": nll(noul.z[rows], noul.answers[rows], kind, t_noul, yes)},
    }


def calibration(scored, rows, t_choice, t_noul):
    out = {}
    for label, (tc, tn) in (("before", (1.0, 1.0)), ("after", (t_choice, t_noul))):
        confidence, correct = confidence_and_correct(scored.log_probs(tc, tn, rows), scored.answers[rows])
        out[label] = ece(confidence, correct)
    return out


def evaluate_run(meta, outputs):
    kind = kind_of(meta["readout"])
    sets = {name: ScoredSet(data, kind) for name, data in outputs.items()}
    temps = fit_temperatures(sets, kind)
    tc, tn = temps["choice"], temps["noul"]

    def correct(name, question_type=None):
        s = sets[name]
        rows = s.rows(question_type)
        return s.log_probs(tc, tn, rows).argmax(-1) == s.answers[rows]

    seen, unseen, ua = sets["banking77_test_seen"], sets["banking77_test_unseen"], sets["uareviews_test"]
    result = {
        "run": meta["run"], "readout": meta["readout"], "device": meta["device"],
        "temperature": temps,
        "accuracy_seen": accuracy_with_interval(correct("banking77_test_seen")),
        "accuracy_heldout": accuracy_with_interval(correct("banking77_test_unseen")),
        "typed_decisions_choice": accuracy_with_interval(correct("typed_decisions_test", "choice")),
        "typed_decisions_noul": accuracy_with_interval(correct("typed_decisions_test", "yes_no")),
        "uareviews_accuracy": accuracy_with_interval(correct("uareviews_test")),
        "uareviews_majority_share": majority_share(ua),
        "ece": {name: calibration(sets[key], sets[key].rows(), tc, tn) for name, key in
                (("seen", "banking77_test_seen"), ("heldout", "banking77_test_unseen"), ("uareviews", "uareviews_test"))},
        "trainable_parameters": meta["trainable_parameters"]["total"],
        "prefill_tokens": {
            "banking77_test": float(np.mean(np.concatenate([seen.prefill, unseen.prefill]))),
            "typed_decisions_test": float(np.mean(sets["typed_decisions_test"].prefill)),
            "uareviews_test": float(np.mean(ua.prefill)),
        },
        "seconds": meta["seconds"],
    }
    result["drop_seen_minus_heldout"] = result["accuracy_seen"]["value"] - result["accuracy_heldout"]["value"]

    flips, n = 0, 0
    for name in ("banking77_test_seen", "banking77_test_unseen"):
        original, reversed_ = sets[name], sets[f"{name}_reversed"]
        assert [i + "~r0" for i in original.ids] == reversed_.ids, "the reversed set does not follow the original"
        changed = np.array(original.predicted_names()) != np.array(reversed_.predicted_names())
        flips, n = flips + int(changed.sum()), n + len(changed)
        result[f"flip_rate_{name.split('_')[-1]}"] = float(changed.mean())
    result["flip_rate"] = flips / n

    if seen.letter_mass is not None:
        td = sets["typed_decisions_test"]
        result["letter_mass"] = {
            "banking77_test": float(np.mean(np.concatenate([seen.letter_mass, unseen.letter_mass]))),
            "typed_decisions_choice": float(np.mean(td.letter_mass[td.rows("choice")])),
            "typed_decisions_noul": float(np.mean(td.letter_mass[td.rows("yes_no")])),
            "uareviews_test": float(np.mean(ua.letter_mass)),
        }
    return result, sets


def reliability_figure(run, sets, temps):
    panels = {}
    for title, key in (("BANKING77 seen intents", "banking77_test_seen"),
                       ("BANKING77 held-out intents", "banking77_test_unseen"), ("UAReviews", "uareviews_test")):
        s = sets[key]
        panels[title] = {f"T = 1": confidence_and_correct(s.log_probs(), s.answers),
                         f"T = {temps['choice']:.2f}": confidence_and_correct(
                             s.log_probs(temps["choice"], temps["noul"]), s.answers)}
    return plot_reliability(panels, title=f"Reliability, {run} (temperature fitted on BANKING77 val)")


def pct(x):
    return f"{100 * x:.1f}"


def ci(a):
    return f"{pct(a['value'])} ± {pct(a['high'] - a['value'])}"


def markdown(results, r0_drop):
    lines = [
        "| readout | seen acc | held-out acc | drop (vs R0) | TD Choice | TD Noul | UAReviews acc (majority) "
        "| ECE seen before→after | ECE held-out before→after | ECE UA before→after | flip rate | prefill tok/decision "
        "| T choice / noul | trainable params |",
        "|" + "---|" * 14,
    ]
    for r in results:
        e = r["ece"]
        lines.append(
            f"| {r['run']} | {ci(r['accuracy_seen'])} | {ci(r['accuracy_heldout'])} "
            f"| {pct(r['drop_seen_minus_heldout'])} ({100 * (r['drop_seen_minus_heldout'] - r0_drop):+.1f}) "
            f"| {ci(r['typed_decisions_choice'])} | {ci(r['typed_decisions_noul'])} "
            f"| {pct(r['uareviews_accuracy']['value'])} ({pct(r['uareviews_majority_share'])}) "
            f"| {e['seen']['before']:.3f} → {e['seen']['after']:.3f} | {e['heldout']['before']:.3f} → {e['heldout']['after']:.3f} "
            f"| {e['uareviews']['before']:.3f} → {e['uareviews']['after']:.3f} | {pct(r['flip_rate'])} "
            f"| {r['prefill_tokens']['banking77_test']:.0f} | {r['temperature']['choice']:.2f} / {r['temperature']['noul']:.2f} "
            f"| {r['trainable_parameters']:,} |")
    lines.append("")
    lines.append("Accuracies in %, ± the 95% normal interval. Drop = seen - held-out accuracy (points), in brackets "
                 "relative to the drop of the untrained R0. Flip rate in % of the 3,080 BANKING77 test queries, "
                 "options reversed, compared by name. Prefill: mean tokens per BANKING77 test decision.")
    for r in results:
        if "letter_mass" in r:
            m = r["letter_mass"]
            lines.append("")
            lines.append(f"R0 probability mass on the K candidate tokens: BANKING77 {m['banking77_test']:.3f}, "
                         f"TD Choice {m['typed_decisions_choice']:.3f}, TD Noul {m['typed_decisions_noul']:.3f}, "
                         f"UAReviews {m['uareviews_test']:.3f}.")
    return "\n".join(lines)


def seed_markdown(results):
    by_readout = {}
    for r in results:
        by_readout.setdefault(r["readout"], []).append(r)
    rows = [rs for rs in by_readout.values() if len(rs) > 1]
    if not rows:
        return ""
    lines = ["| run | seen acc | held-out acc | TD Choice | TD Noul | UAReviews | ECE seen after | flip rate |",
             "|" + "---|" * 8]
    for rs in rows:
        for r in rs:
            lines.append(f"| {r['run']} | {ci(r['accuracy_seen'])} | {ci(r['accuracy_heldout'])} "
                         f"| {ci(r['typed_decisions_choice'])} | {ci(r['typed_decisions_noul'])} "
                         f"| {pct(r['uareviews_accuracy']['value'])} | {r['ece']['seen']['after']:.3f} | {pct(r['flip_rate'])} |")
    return "\n".join(lines)


def closest_pair(results):
    """The two trained readouts (first seed) closest in held-out accuracy."""
    trained = [r for r in results if r["readout"] != "r0_letters" and r["run"].endswith("seed1234")]
    pairs = [(abs(a["accuracy_heldout"]["value"] - b["accuracy_heldout"]["value"]), a["readout"], b["readout"])
             for i, a in enumerate(trained) for b in trained[i + 1:]]
    return sorted(pairs)[0] if pairs else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", default=str(EVAL_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.eval_dir)
    order = lambda run: (runs[run][0]["readout"], run)
    results, scored = [], {}
    for run in sorted(runs, key=order):
        result, sets = evaluate_run(*runs[run])
        results.append(result)
        scored[run] = sets

    r0 = next((r for r in results if r["readout"] == "r0_letters"), None)
    r0_drop = r0["drop_seen_minus_heldout"] if r0 else 0.0
    first_seed = [r for r in results if r["readout"] == "r0_letters" or r["run"].endswith("seed1234")]
    best = max(first_seed, key=lambda r: r["accuracy_heldout"]["value"])
    for r in results:
        fig = reliability_figure(r["run"], scored[r["run"]], r["temperature"])
        fig.savefig(out_dir / "plots" / f"reliability_{r['run']}.png", dpi=130)

    pair = closest_pair(results)
    report = {"runs": results, "best_heldout": best["run"],
              "closest_in_heldout_accuracy": pair and {"gap": pair[0], "readouts": [pair[1], pair[2]]}}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    text = ["# Part 2: readouts", "", markdown(first_seed, r0_drop), "",
            f"Best held-out accuracy: {best['run']} (its reliability diagram: plots/reliability_{best['run']}.png).", ""]
    if pair:
        text.append(f"Closest trained readouts in held-out accuracy: {pair[1]} and {pair[2]} "
                    f"(gap {100 * pair[0]:.1f} points); retrained with a second seed.")
    seeds = seed_markdown(results)
    if seeds:
        text += ["", "## Two seeds", "", seeds]
    (out_dir / "report.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
