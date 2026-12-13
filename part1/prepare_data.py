"""Fix the evaluation data once and save it to disk.

    python -m part1.prepare_data

Writes:
    data/gsm8k_sample.jsonl  300 GSM8K test problems chosen with the config seed
    data/humaneval.jsonl     all 164 HumanEval problems (also the harness problem file)

Every later script reads these files, so every configuration runs on the
same problems.
"""

import random

from datasets import load_dataset

from part1.scoring import parse_gsm8k_gold
from part1.utils import load_config, write_jsonl


def prepare_gsm8k(n_problems, seed, path):
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(dataset)), n_problems))

    rows = []
    for index in indices:
        item = dataset[index]
        rows.append({
            "id": index,  # row index in the GSM8K test split
            "question": item["question"],
            "gold": parse_gsm8k_gold(item["answer"]),
            "gold_solution": item["answer"],
        })
    write_jsonl(path, rows)
    print(f"GSM8K: saved {len(rows)} of {len(dataset)} test problems to {path}")


def prepare_humaneval(path):
    dataset = load_dataset("openai/openai_humaneval", split="test")
    rows = []
    for item in dataset:
        rows.append({
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "canonical_solution": item["canonical_solution"],
            "test": item["test"],
            "entry_point": item["entry_point"],
        })
    write_jsonl(path, rows)
    print(f"HumanEval: saved {len(rows)} problems to {path}")


def main():
    config = load_config()
    prepare_gsm8k(config["data"]["gsm8k_n_problems"], config["seed"], config["data"]["gsm8k_file"])
    prepare_humaneval(config["data"]["humaneval_file"])


if __name__ == "__main__":
    main()
