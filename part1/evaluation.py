"""Scoring a list of generated answers. Used for every model and configuration."""

import subprocess
import sys

from part1.scoring import accuracy_with_ci, extract_code, extract_gsm8k_answer, is_correct
from part1.utils import read_jsonl, write_jsonl


def answer_stats(answers):
    """Mean answer length, the share of answers cut at the limit or empty,
    and (when the answers have "passes") the mean answer tokens per forward pass."""
    n = len(answers)
    n_cut = sum(1 for a in answers if not a["finished"])
    n_empty = sum(1 for a in answers if a["response"].strip() == "")
    n_cut_or_empty = sum(1 for a in answers if not a["finished"] or a["response"].strip() == "")
    stats = {
        "mean_answer_tokens": sum(a["n_tokens"] for a in answers) / n,
        "share_cut": n_cut / n,
        "share_empty": n_empty / n,
        "share_cut_or_empty": n_cut_or_empty / n,
    }
    if all("passes" in a for a in answers):
        # per row: answer tokens up to <|im_end|> / passes while the row was unfinished
        stats["mean_tokens_per_pass"] = sum(a["n_tokens"] / a["passes"] for a in answers) / n
    return stats


def score_gsm8k(problems, answers):
    """Return one row per problem and a summary."""
    rows = []
    for problem, answer in zip(problems, answers):
        predicted = extract_gsm8k_answer(answer["response"])
        rows.append({
            "id": problem["id"],
            "gold": problem["gold"],
            "predicted": predicted,
            "correct": is_correct(predicted, problem["gold"]),
            **answer,
        })

    accuracy, half_width = accuracy_with_ci([row["correct"] for row in rows])
    summary = {"accuracy": accuracy, "ci95_half_width": half_width, "n": len(rows)}
    summary.update(answer_stats(answers))
    return rows, summary


def score_humaneval(problems, answers, samples_path, problems_path):
    """Run the official harness on the first Python block of every answer.

    The harness runs prompt + completion + tests. Our completion is the whole
    function from the answer, so it redefines the function from the prompt,
    which Python allows.

    The harness executes model-generated code: run it only in a sandbox
    (a Colab / Kaggle VM or a container), never on your own machine.
    """
    samples = []
    for problem, answer in zip(problems, answers):
        samples.append({"task_id": problem["task_id"], "completion": extract_code(answer["response"])})
    write_jsonl(samples_path, samples)

    # in a fresh process: the harness forks, and this process holds the model (see run_humaneval.py)
    command = [sys.executable, "-m", "part1.run_humaneval", str(samples_path), str(problems_path)]
    subprocess.run(command, check=True)

    # the harness writes one row per sample with "passed" next to the samples file
    harness_rows = read_jsonl(str(samples_path) + "_results.jsonl")
    rows = []
    for harness_row, answer in zip(harness_rows, answers):
        rows.append({
            "task_id": harness_row["task_id"],
            "passed": harness_row["passed"],
            "result": harness_row["result"],
            "completion": harness_row["completion"],
            **answer,
        })

    # one sample per task, so pass@1 is the share of tasks whose sample passed
    summary = {"pass@1": sum(1 for row in rows if row["passed"]) / len(rows), "n": len(rows)}
    summary.update(answer_stats(answers))
    return rows, summary
