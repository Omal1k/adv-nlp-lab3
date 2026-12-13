"""Run the official HumanEval harness in a process of its own.

    python -m part1.run_humaneval <samples.jsonl> <problems.jsonl>

The harness starts a new process for every program (multiprocessing.Manager,
that is os.fork). Forking the process that holds the models fails on Kaggle
(filelock, imported by transformers, refuses the fork) and forking a process
that has started CUDA is unsafe anyway. So evaluation.score_humaneval runs
this script in a fresh Python process that imports nothing but the harness.

The harness writes <samples.jsonl>_results.jsonl with "passed" for every sample.
It executes model-generated code: run it only in a sandbox (a Colab / Kaggle VM
or a container), never on your own machine.
"""

import sys

from human_eval.evaluation import evaluate_functional_correctness


def main():
    samples_path = sys.argv[1]
    problems_path = sys.argv[2]
    evaluate_functional_correctness(samples_path, k=[1], n_workers=4, timeout=3.0, problem_file=problems_path)


if __name__ == "__main__":
    main()
