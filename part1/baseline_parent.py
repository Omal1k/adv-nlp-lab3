"""Baseline: the autoregressive parent on GSM8K and HumanEval.

    python -m part1.baseline_parent

Greedy decoding with the key-value cache, answers cut at 512 tokens.
Writes to results/:
    parent_gsm8k.jsonl                  one row per problem (answer, prediction, correct)
    parent_humaneval_samples.jsonl      the completions given to the harness
    parent_humaneval.jsonl              one row per task (passed, harness result)
    parent_summary.json                 metrics, run times, hardware and config
"""

import time

import torch
import transformers

from part1.evaluation import score_gsm8k, score_humaneval
from part1.models import count_parameters, generate_parent, load_model
from part1.prompts import build_prompt, gsm8k_message, humaneval_message
from part1.utils import load_config, read_jsonl, set_seed, write_json, write_jsonl


def main():
    config = load_config()
    set_seed(config["seed"])
    results_dir = config["results_dir"]
    max_new_tokens = config["generation"]["max_new_tokens"]
    batch_size = config["generation"]["parent_batch_size"]

    gsm8k = read_jsonl(config["data"]["gsm8k_file"])
    humaneval = read_jsonl(config["data"]["humaneval_file"])

    model, tokenizer = load_model(config["models"]["parent"], config["device"], config["dtype"])

    # ---------- GSM8K ----------
    prompts = [build_prompt(tokenizer, gsm8k_message(p["question"])) for p in gsm8k]
    start_time = time.time()
    answers, _ = generate_parent(model, tokenizer, prompts, max_new_tokens, batch_size)
    gsm8k_seconds = time.time() - start_time

    gsm8k_rows, gsm8k_summary = score_gsm8k(gsm8k, answers)
    gsm8k_summary["run_seconds"] = gsm8k_seconds
    write_jsonl(f"{results_dir}/parent_gsm8k.jsonl", gsm8k_rows)
    print(f"GSM8K accuracy: {gsm8k_summary['accuracy']:.3f} +- {gsm8k_summary['ci95_half_width']:.3f}")

    # ---------- HumanEval ----------
    prompts = [build_prompt(tokenizer, humaneval_message(p["prompt"])) for p in humaneval]
    start_time = time.time()
    answers, _ = generate_parent(model, tokenizer, prompts, max_new_tokens, batch_size)
    humaneval_seconds = time.time() - start_time

    humaneval_rows, humaneval_summary = score_humaneval(
        humaneval,
        answers,
        samples_path=f"{results_dir}/parent_humaneval_samples.jsonl",
        problems_path=config["data"]["humaneval_file"],
    )
    humaneval_summary["run_seconds"] = humaneval_seconds
    write_jsonl(f"{results_dir}/parent_humaneval.jsonl", humaneval_rows)
    print(f"HumanEval pass@1: {humaneval_summary['pass@1']:.3f}")

    # ---------- summary ----------
    summary = {
        "model": config["models"]["parent"],
        "n_parameters": count_parameters(model),
        "gsm8k": gsm8k_summary,
        "humaneval": humaneval_summary,
        "decoding": "greedy, key-value cache, batched with left padding",
        "batch_size": batch_size,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "config": config,
    }
    write_json(f"{results_dir}/parent_summary.json", summary)
    print(f"Saved to {results_dir}/parent_summary.json")


if __name__ == "__main__":
    main()
