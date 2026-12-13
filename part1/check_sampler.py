"""Step 3: tests of the batched sampler on the GPU.

    python -m part1.check_sampler

1. Batch size 1: our threshold rule at tau=0.9 reproduces the model's own
   generate(threshold=0.9, small_block_size=8, use_block_cache=False,
   temperature=0) token for token on 20 problems.
2. Batch size 1: low_confidence with k=1 reproduces threshold with tau=1.0
   on the same 20 problems.
3. A batch of 8 gives the same answers as the 8 problems one by one
   (threshold, tau=0.9). Where a token differs, we report at the first
   difference the top-1 margin, the distance to tau and the gap between the
   confidences of the competing positions, next to the median of each over
   all commits. fp16 kernels change with the batch size, so a difference is
   expected only at a near-tie (below 0.02).

Tokens are compared over the common length: the reference adds one token
after its last block, ours stops at the first block boundary past the limit.
Saves results/sampler_checks.json.
"""

import statistics

import torch

from part1.models import load_model
from part1.prompts import build_prompt, gsm8k_message
from part1.sampler import generate_batch
from part1.utils import load_config, read_jsonl, set_seed, write_json


def same_tokens(a, b):
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def reference_tokens(model, ids, max_new_tokens, threshold, sampler_config):
    output = model.generate(
        torch.tensor([ids], device=model.device),
        max_new_tokens=max_new_tokens,
        threshold=threshold,
        block_size=sampler_config["block_size"],
        small_block_size=sampler_config["small_block_size"],
        use_block_cache=False,
        temperature=0,
    )
    return output[0, len(ids):].tolist()


def our_tokens(model, ids, rule, max_new_tokens, sampler_config, threshold=1.0, k=1, trace=False):
    rows, _ = generate_batch(
        model,
        ids,
        rule,
        max_new_tokens,
        threshold=threshold,
        k=k,
        seeds=[0] * len(ids),
        block_size=sampler_config["block_size"],
        small_block_size=sampler_config["small_block_size"],
        trace=trace,
    )
    return rows


# ---------- diagnostics for a batch / single difference ----------

def committed_tokens(step):
    return [token for token, commit in zip(step["tokens"], step["commit"]) if commit]


def entries_differ(a, b):
    if a["kind"] != b["kind"]:
        return True
    if a["kind"] == "next_token":
        return a["token"] != b["token"]
    return a["commit"] != b["commit"] or committed_tokens(a) != committed_tokens(b)


def first_different_step(trace_a, trace_b):
    """The first trace entry where the two runs commit different positions or tokens.

    A trace has two kinds of entries: "sub_block" (one step of the rule) and
    "next_token" (the token predicted after a block or after the prefill).
    Returns None if the traces agree on their common length.
    """
    for index, (a, b) in enumerate(zip(trace_a, trace_b)):
        if entries_differ(a, b):
            return index
    return None


def confidence_gap(step):
    """Gap between the two most confident masked positions (None if only one is masked)."""
    values = sorted((c for c, m in zip(step["confidence"], step["masked"]) if m), reverse=True)
    if len(values) < 2:
        return None
    return values[0] - values[1]


def diagnose(step_single, step_batch, threshold):
    """Near-tie measures at the positions where the two runs disagree."""
    if step_single["kind"] == "next_token" or step_batch["kind"] == "next_token":
        # only the argmax of one position can flip here
        return {
            "kind": "next_token",
            "top1_margin": step_single.get("margin"),
            "distance_to_tau": None,
            "confidence_gap": None,
        }

    positions = []
    for i in range(len(step_single["commit"])):
        if not step_single["masked"][i]:
            continue
        commit_differs = step_single["commit"][i] != step_batch["commit"][i]
        token_differs = step_single["commit"][i] and step_single["tokens"][i] != step_batch["tokens"][i]
        if commit_differs or token_differs:
            positions.append(i)

    return {
        "kind": "sub_block",
        "positions": positions,
        "top1_margin": min(step_single["margin"][i] for i in positions),
        "distance_to_tau": min(abs(step_single["confidence"][i] - threshold) for i in positions),
        "confidence_gap": confidence_gap(step_single),
        "confidence_single": [step_single["confidence"][i] for i in positions],
        "confidence_batch": [step_batch["confidence"][i] for i in positions],
    }


def medians_over_commits(traces, threshold):
    """Median of each near-tie measure over all commits of the single runs."""
    margins, distances, gaps = [], [], []
    for trace in traces:
        for step in trace:
            if step["kind"] == "next_token":
                margins.append(step["margin"])
                continue
            for i, commit in enumerate(step["commit"]):
                if commit:
                    margins.append(step["margin"][i])
                    distances.append(abs(step["confidence"][i] - threshold))
            gap = confidence_gap(step)
            if gap is not None:
                gaps.append(gap)
    return {
        "top1_margin": statistics.median(margins),
        "distance_to_tau": statistics.median(distances),
        "confidence_gap": statistics.median(gaps),
    }


def main():
    config = load_config()
    set_seed(config["seed"])
    sampler_config = config["sampler"]
    checks = config["checks"]
    max_new_tokens = config["generation"]["max_new_tokens"]

    model, tokenizer = load_model(config["models"]["diffusion"], config["device"], config["dtype"], trust_remote_code=True)
    problems = read_jsonl(config["data"]["gsm8k_file"])
    prompts = [build_prompt(tokenizer, gsm8k_message(p["question"])) for p in problems]
    prompt_ids = [tokenizer(prompt)["input_ids"] for prompt in prompts]
    report = {}

    # 1 and 2: batch size 1 against the reference and low_confidence k=1 against tau=1
    reference_rows = []
    for index in range(checks["n_reference_problems"]):
        ids = prompt_ids[index]
        reference = reference_tokens(model, ids, max_new_tokens, 0.9, sampler_config)
        ours = our_tokens(model, [ids], "threshold", max_new_tokens, sampler_config, threshold=0.9)[0]["token_ids"]
        tau_one = our_tokens(model, [ids], "threshold", max_new_tokens, sampler_config, threshold=1.0)[0]["token_ids"]
        low_confidence = our_tokens(model, [ids], "low_confidence", max_new_tokens, sampler_config, k=1)[0]["token_ids"]
        reference_rows.append({
            "problem": problems[index]["id"],
            "tau_0.9_equals_reference": same_tokens(ours, reference),
            "low_confidence_k1_equals_tau_1": same_tokens(low_confidence, tau_one),
            "reference_tokens": len(reference),
        })
        print(reference_rows[-1])

    report["reference"] = {
        "n": len(reference_rows),
        "tau_0.9_equals_reference": sum(r["tau_0.9_equals_reference"] for r in reference_rows),
        "low_confidence_k1_equals_tau_1": sum(r["low_confidence_k1_equals_tau_1"] for r in reference_rows),
        "rows": reference_rows,
    }

    # 3: a batch of 8 against the 8 problems one by one, with step traces
    n_batch = checks["n_batch_problems"]
    batch_rows = our_tokens(model, prompt_ids[:n_batch], "threshold", max_new_tokens, sampler_config, threshold=0.9, trace=True)
    single_rows = []
    for index in range(n_batch):
        single_rows.append(our_tokens(model, [prompt_ids[index]], "threshold", max_new_tokens, sampler_config, threshold=0.9, trace=True)[0])

    medians = medians_over_commits([row["trace"] for row in single_rows], 0.9)
    batch_report = []
    for index in range(n_batch):
        single, batched = single_rows[index], batch_rows[index]
        entry = {"problem": problems[index]["id"], "same_answer": same_tokens(single["token_ids"], batched["token_ids"])}
        if not entry["same_answer"]:
            step = first_different_step(single["trace"], batched["trace"])
            if step is None:
                entry["first_difference"] = {"note": "the traces agree on their common length"}
            else:
                details = diagnose(single["trace"][step], batched["trace"][step], 0.9)
                measures = [details["top1_margin"], details["distance_to_tau"], details["confidence_gap"]]
                details["near_tie"] = any(m is not None and m < checks["near_tie"] for m in measures)
                entry["first_difference"] = {"step": step, **details}
        batch_report.append(entry)
        print(entry)

    report["batch"] = {
        "n": n_batch,
        "same_answer": sum(e["same_answer"] for e in batch_report),
        "medians_over_all_commits": medians,
        "rows": batch_report,
    }

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    report["gpu"] = gpu
    write_json(f"{config['results_dir']}/sampler_checks.json", report)

    print("=" * 80)
    print(f"tau=0.9 equals model.generate: {report['reference']['tau_0.9_equals_reference']} / {len(reference_rows)}")
    print(f"low_confidence k=1 equals tau=1: {report['reference']['low_confidence_k1_equals_tau_1']} / {len(reference_rows)}")
    print(f"batch of {n_batch} equals one by one: {report['batch']['same_answer']} / {n_batch}")
    print(f"medians over all commits: {medians}")
    print(f"saved to {config['results_dir']}/sampler_checks.json")


if __name__ == "__main__":
    main()
