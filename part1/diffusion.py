"""Running one sampler setting of the diffusion model over a list of prompts."""

import time

import torch
from tqdm import tqdm

from part1.models import make_answer
from part1.sampler import generate_batch


def setting_name(setting):
    """threshold_0.9, low_confidence_k2, random_k4, ..."""
    if setting["rule"] == "threshold":
        return f"threshold_{setting['threshold']}"
    return f"{setting['rule']}_k{setting['k']}"


def synchronize():
    """Wait for the GPU, so that wall-clock times include all queued work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_diffusion(model, tokenizer, prompts, setting, batch_size, max_new_tokens, sampler_config):
    """Generate answers for all prompts with one rule setting.

    setting         {"rule": ..., "threshold": ...} or {"rule": ..., "k": ...}
    sampler_config  the "sampler" section of config.yaml

    Returns (answers, stats). Every answer is make_answer(...) plus "passes";
    stats has the number of batched forward calls and the wall-clock seconds.
    """
    answers = []
    n_calls = 0
    synchronize()
    start_time = time.time()

    for batch_start in tqdm(range(0, len(prompts), batch_size), desc=setting_name(setting)):
        batch_prompts = prompts[batch_start:batch_start + batch_size]
        prompt_ids = [tokenizer(prompt)["input_ids"] for prompt in batch_prompts]
        # the random rule: one generator per problem, seeded by its index in the list
        seeds = [sampler_config["random_seed"] + batch_start + i for i in range(len(batch_prompts))]

        rows, calls = generate_batch(
            model,
            prompt_ids,
            setting["rule"],
            max_new_tokens,
            threshold=setting.get("threshold", 1.0),
            k=setting.get("k", 1),
            seeds=seeds,
            block_size=sampler_config["block_size"],
            small_block_size=sampler_config["small_block_size"],
        )
        n_calls += calls
        for row in rows:
            answer = make_answer(row["token_ids"], tokenizer, max_new_tokens)
            answer["passes"] = row["passes"]
            answers.append(answer)

    synchronize()
    stats = {"forward_calls": n_calls, "seconds": time.time() - start_time}
    return answers, stats
