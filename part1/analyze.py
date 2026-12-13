"""Tables, paired tests and plots for the Part 1 report. Runs on a laptop, no GPU.

    python -m part1.analyze

Reads results/parent_*.json(l), results/sweep/ and results/speed.json and writes
    results/part1_report.md              all tables
    results/plots/accuracy_vs_speed.png  GSM8K accuracy against answer tokens/s at batch size 1
    results/plots/speedup_vs_batch.png   speedup of tau=0.9 over the parent against the batch size
Missing inputs are skipped with a note, so it can run after every step.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part1.diffusion import setting_name
from part1.stats import mcnemar_exact, paired_bootstrap
from part1.utils import load_config, read_json, read_jsonl

# Fast-dLLM v2, Table 1 (arXiv 2509.26328): measured with the authors' protocol,
# so only the ordering can be compared with ours, not the values.
PUBLISHED = {
    "parent": {"gsm8k": 57.0, "humaneval": 42.1},          # Qwen2.5-1.5B
    "threshold_1.0": {"gsm8k": 62.0, "humaneval": 43.9},   # Fast-dLLM v2 1.5B, one token per step
}

# LLaDA 8B Base, one token per step over a 256-token canvas (Nie et al., 2025)
LLADA_CONFIDENCE, LLADA_RANDOM = 70.0, 21.3


def percent(x):
    return f"{100 * x:.1f}"


def parent_tokens_per_pass(row):
    """The parent makes one token per pass; the pass that produces <|im_end|> counts too."""
    if row["finished"]:
        return row["n_tokens"] / (row["n_tokens"] + 1)
    return 1.0


def load_results(results_dir, config):
    """Return {name: {"rows": [...], "summary": {...}, "humaneval": summary or None}}."""
    results = {}

    parent_rows_path = results_dir / "parent_gsm8k.jsonl"
    if parent_rows_path.exists():
        rows = read_jsonl(parent_rows_path)
        parent_summary = read_json(results_dir / "parent_summary.json")
        summary = dict(parent_summary["gsm8k"])
        summary["mean_tokens_per_pass"] = sum(parent_tokens_per_pass(r) for r in rows) / len(rows)
        summary["share_cut_or_empty"] = sum(1 for r in rows if not r["finished"] or r["response"].strip() == "") / len(rows)
        results["parent"] = {"rows": rows, "summary": summary, "humaneval": parent_summary["humaneval"]}

    for setting in config["sweep"]["gsm8k"]:
        name = setting_name(setting)
        rows_path = results_dir / "sweep" / f"{name}_gsm8k.jsonl"
        if not rows_path.exists():
            continue
        humaneval_path = results_dir / "sweep" / f"{name}_humaneval_summary.json"
        results[name] = {
            "rows": read_jsonl(rows_path),
            "summary": read_json(results_dir / "sweep" / f"{name}_gsm8k_summary.json"),
            "humaneval": read_json(humaneval_path) if humaneval_path.exists() else None,
        }
    return results


def main_table(results):
    lines = [
        "| configuration | GSM8K accuracy, % (95% CI) | HumanEval pass@1, % | answer tokens / pass "
        "| mean answer length | cut at 512 or empty, % | published GSM8K | published HumanEval |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        s = result["summary"]
        humaneval = percent(result["humaneval"]["pass@1"]) if result["humaneval"] else ""
        published = PUBLISHED.get(name, {})
        lines.append(
            f"| {name} | {percent(s['accuracy'])} ± {percent(s['ci95_half_width'])} | {humaneval} "
            f"| {s['mean_tokens_per_pass']:.2f} | {s['mean_answer_tokens']:.0f} | {percent(s['share_cut_or_empty'])} "
            f"| {published.get('gsm8k', '')} | {published.get('humaneval', '')} |"
        )
    return lines


def correct_flags(result):
    return [row["correct"] for row in result["rows"]]


def paired_table(results):
    """Every configuration against the parent on the same 300 problems."""
    if "parent" not in results:
        return ["(no parent results yet)"], []
    parent = correct_flags(results["parent"])
    lines = [
        "| configuration | accuracy − parent, points | 95% paired bootstrap CI | McNemar p |",
        "|---|---|---|---|",
    ]
    worse_thresholds = []
    for name, result in results.items():
        if name == "parent":
            continue
        difference, low, high = paired_bootstrap(correct_flags(result), parent)
        p_value = mcnemar_exact(correct_flags(result), parent)
        lines.append(f"| {name} | {100 * difference:+.1f} | [{100 * low:+.1f}, {100 * high:+.1f}] | {p_value:.3f} |")
        if result["summary"]["setting"]["rule"] == "threshold" and high < 0:
            worse_thresholds.append(result["summary"]["setting"]["threshold"])
    return lines, worse_thresholds


def confidence_vs_random_table(results):
    """low_confidence (k=1 is tau=1.0) against random at k = 1, 2, 4."""
    lines = [
        "| k | low_confidence, % | random, % | gap, points (95% CI) |",
        "|---|---|---|---|",
    ]
    for k in [1, 2, 4]:
        confidence_name = "threshold_1.0" if k == 1 else f"low_confidence_k{k}"
        random_name = f"random_k{k}"
        if confidence_name not in results or random_name not in results:
            continue
        a, b = correct_flags(results[confidence_name]), correct_flags(results[random_name])
        difference, low, high = paired_bootstrap(a, b)
        lines.append(
            f"| {k} | {percent(sum(a) / len(a))} | {percent(sum(b) / len(b))} "
            f"| {100 * difference:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] |"
        )
    lines.append(f"| LLaDA 8B Base, 1 token/step, 256 canvas | {LLADA_CONFIDENCE} | {LLADA_RANDOM} | {LLADA_CONFIDENCE - LLADA_RANDOM:+.1f} |")
    return lines


def speed_table(speed):
    lines = [
        "| run | batch | answer tokens/s | calls / answer token | ms / call | speedup | = calls ratio | × time-per-call ratio | accuracy (48), % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in speed["runs"]:
        lines.append(
            f"| {run['name']} | {run['batch_size']} | {run['tokens_per_second']:.1f} | {run['calls_per_token']:.3f} "
            f"| {1000 * run['seconds_per_call']:.1f} | {run['speedup']:.2f} | {run['calls_ratio']:.2f} "
            f"| {run['time_per_call_ratio']:.2f} | {percent(run['accuracy'])} |"
        )
    slower = [run["name"] for run in speed["runs"] if run["batch_size"] == 1 and run["model"] == "diffusion" and run["speedup"] < 1]
    return lines, slower


def plot_accuracy_vs_speed(results, speed, path):
    runs = [run for run in speed["runs"] if run["batch_size"] == 1]
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in runs:
        if run["name"] not in results:
            continue
        accuracy = 100 * results[run["name"]]["summary"]["accuracy"]
        is_parent = run["model"] == "parent"
        ax.scatter(run["tokens_per_second"], accuracy, marker="*" if is_parent else "o", s=120 if is_parent else 40,
                   color="black" if is_parent else "tab:blue")
        ax.annotate(run["name"], (run["tokens_per_second"], accuracy), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("answer tokens per second (batch size 1, 48 problems)")
    ax.set_ylabel("GSM8K accuracy, % (300 problems)")
    ax.set_title(f"Accuracy against speed, {speed['gpu']}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_speedup_vs_batch(speed, path):
    runs = [run for run in speed["runs"] if run["name"] == "threshold_0.9"]
    runs.sort(key=lambda run: run["batch_size"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["batch_size"] for r in runs], [r["speedup"] for r in runs], marker="o", label="tau = 0.9")
    ax.axhline(1.0, color="gray", linestyle="--", label="parent")
    ax.set_xscale("log", base=2)
    ax.set_xticks([r["batch_size"] for r in runs], [str(r["batch_size"]) for r in runs])
    ax.set_xlabel("batch size")
    ax.set_ylabel("speedup over the parent (answer tokens/s)")
    ax.set_title(f"Speedup against batch size, {speed['gpu']}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    config = load_config()
    results_dir = Path(config["results_dir"])
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(results_dir, config)
    report = ["# Part 1 results", ""]

    report += ["## Accuracy and decoding statistics", ""]
    report += main_table(results)
    report += ["", "Published values: Fast-dLLM v2 Table 1, authors' protocol; compare the ordering, not the values.", ""]

    report += ["## Paired comparison with the parent (300 GSM8K problems)", ""]
    lines, worse_thresholds = paired_table(results)
    report += lines
    report += ["", f"Thresholds with accuracy significantly below the parent (CI below 0): {worse_thresholds}", ""]

    report += ["## Confidence order against random order", ""]
    report += confidence_vs_random_table(results)
    report += [""]

    speed_path = results_dir / "speed.json"
    if speed_path.exists():
        speed = read_json(speed_path)
        lines, slower = speed_table(speed)
        report += [f"## Speed ({speed['gpu']}, {speed['n_problems']} problems)", ""]
        report += lines
        report += ["", f"Diffusion settings slower than the parent at batch size 1: {slower}", ""]
        plot_accuracy_vs_speed(results, speed, plots_dir / "accuracy_vs_speed.png")
        plot_speedup_vs_batch(speed, plots_dir / "speedup_vs_batch.png")
        report += ["![accuracy vs speed](plots/accuracy_vs_speed.png)", "", "![speedup vs batch](plots/speedup_vs_batch.png)", ""]
    else:
        report += ["(no results/speed.json yet)", ""]

    (results_dir / "part1_report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
