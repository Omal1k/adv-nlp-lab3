"""Step 5: decoding speed of the parent and the diffusion model.

    python -m part1.speed

All runs use the same first 48 of the 300 GSM8K problems:
- batch size 1: the parent, threshold tau in {1.0, 0.9, 0.7} and the most
  accurate fixed-k setting of the sweep (read from results/sweep/);
- batch sizes 4 and 16: the parent and tau = 0.9.
The diffusion runs use the same sampler code as the sweep (no block cache).

For every run we report answer tokens per second, batched forward calls per
answer token and the mean time per call. Since
    tokens per second = 1 / (calls per token * seconds per call),
the speedup over the parent at the same batch size is exactly
    (parent calls per token / calls per token) * (parent seconds per call / seconds per call).
Saves results/speed.json.
"""

import time
from pathlib import Path

import torch

from part1.diffusion import run_diffusion, setting_name, synchronize
from part1.models import generate_parent, load_model
from part1.prompts import build_prompt, gsm8k_message
from part1.scoring import extract_gsm8k_answer, is_correct
from part1.utils import load_config, read_json, read_jsonl, set_seed, write_json

FIXED_K_RULES = ["low_confidence", "margin", "random"]


def most_accurate_fixed_k(results_dir):
    """The fixed-k setting with the best GSM8K accuracy in the sweep."""
    best = None
    for path in sorted(Path(results_dir, "sweep").glob("*_gsm8k_summary.json")):
        summary = read_json(path)
        if summary["setting"]["rule"] not in FIXED_K_RULES:
            continue
        if best is None or summary["accuracy"] > best["accuracy"]:
            best = summary
    if best is None:
        raise SystemExit("no fixed-k results in results/sweep/: run part1.sweep first")
    return best["setting"]


def describe_run(name, model_kind, batch_size, problems, answers, n_calls, seconds):
    answer_tokens = sum(answer["n_tokens"] for answer in answers)
    correct = [is_correct(extract_gsm8k_answer(a["response"]), p["gold"]) for p, a in zip(problems, answers)]
    return {
        "name": name,
        "model": model_kind,
        "batch_size": batch_size,
        "answer_tokens": answer_tokens,
        "seconds": seconds,
        "forward_calls": n_calls,
        "tokens_per_second": answer_tokens / seconds,
        "calls_per_token": n_calls / answer_tokens,
        "seconds_per_call": seconds / n_calls,
        "accuracy": sum(correct) / len(correct),
    }


def time_parent(model, tokenizer, prompts, problems, batch_size, max_new_tokens):
    synchronize()
    start_time = time.time()
    answers, n_calls = generate_parent(model, tokenizer, prompts, max_new_tokens, batch_size)
    synchronize()
    seconds = time.time() - start_time
    return describe_run("parent", "parent", batch_size, problems, answers, n_calls, seconds)


def time_diffusion(model, tokenizer, prompts, problems, setting, batch_size, max_new_tokens, sampler_config):
    answers, stats = run_diffusion(model, tokenizer, prompts, setting, batch_size, max_new_tokens, sampler_config)
    return describe_run(setting_name(setting), "diffusion", batch_size, problems, answers, stats["forward_calls"], stats["seconds"])


def add_speedups(runs):
    """Speedup over the parent at the same batch size, split into two ratios."""
    parents = {run["batch_size"]: run for run in runs if run["model"] == "parent"}
    for run in runs:
        parent = parents[run["batch_size"]]
        run["speedup"] = run["tokens_per_second"] / parent["tokens_per_second"]
        run["calls_ratio"] = parent["calls_per_token"] / run["calls_per_token"]
        run["time_per_call_ratio"] = parent["seconds_per_call"] / run["seconds_per_call"]


def main():
    config = load_config()
    set_seed(config["seed"])
    speed_config = config["speed"]
    sampler_config = config["sampler"]
    max_new_tokens = config["generation"]["max_new_tokens"]

    problems = read_jsonl(config["data"]["gsm8k_file"])[:speed_config["n_problems"]]
    batch_1_settings = list(speed_config["batch_1_settings"]) + [most_accurate_fixed_k(config["results_dir"])]

    parent, parent_tokenizer = load_model(config["models"]["parent"], config["device"], config["dtype"])
    diffusion, diffusion_tokenizer = load_model(config["models"]["diffusion"], config["device"], config["dtype"], trust_remote_code=True)
    prompts = [build_prompt(parent_tokenizer, gsm8k_message(p["question"])) for p in problems]

    # warm-up: the first CUDA calls are slow and must not be timed
    generate_parent(parent, parent_tokenizer, prompts[:2], max_new_tokens, 2)
    run_diffusion(diffusion, diffusion_tokenizer, prompts[:2], batch_1_settings[1], 2, max_new_tokens, sampler_config)

    runs = []
    runs.append(time_parent(parent, parent_tokenizer, prompts, problems, 1, max_new_tokens))
    for setting in batch_1_settings:
        runs.append(time_diffusion(diffusion, diffusion_tokenizer, prompts, problems, setting, 1, max_new_tokens, sampler_config))

    for batch_size in speed_config["larger_batch_sizes"]:
        runs.append(time_parent(parent, parent_tokenizer, prompts, problems, batch_size, max_new_tokens))
        setting = speed_config["larger_batch_setting"]
        runs.append(time_diffusion(diffusion, diffusion_tokenizer, prompts, problems, setting, batch_size, max_new_tokens, sampler_config))

    add_speedups(runs)
    for run in runs:
        print(
            f"{run['name']:22s} batch {run['batch_size']:2d}: {run['tokens_per_second']:7.1f} tok/s, "
            f"{run['calls_per_token']:.3f} calls/token, {1000 * run['seconds_per_call']:.1f} ms/call, "
            f"speedup {run['speedup']:.2f} = {run['calls_ratio']:.2f} x {run['time_per_call_ratio']:.2f}"
        )

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    write_json(f"{config['results_dir']}/speed.json", {"gpu": gpu, "n_problems": len(problems), "runs": runs})
    print(f"saved to {config['results_dir']}/speed.json")


if __name__ == "__main__":
    main()
