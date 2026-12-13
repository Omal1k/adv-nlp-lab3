"""Check both models on five prompts before any long run.

    python -m part1.sanity_check

1. Both tokenizers render the same chat prompt and the same token ids.
2. Both models answer 3 GSM8K and 2 HumanEval prompts with greedy decoding;
   every answer is printed and flagged if it looks broken (empty, cut at the
   token limit, no \\boxed{}, no code block).

Read the printed answers yourself: garbled text or endless repetition means
a wrong dtype, chat template or decoding setting.
Saves everything to results/sanity_check.json.
"""

from part1.models import IM_END_ID, generate_diffusion, generate_parent, load_model
from part1.prompts import build_prompt, gsm8k_message, humaneval_message
from part1.scoring import extract_gsm8k_answer, find_last_boxed, is_correct
from part1.utils import load_config, read_jsonl, set_seed, write_json


def check_tokenizers(parent_tokenizer, diffusion_tokenizer, prompts):
    """Both tokenizers must give the same prompt text and the same token ids."""
    for tokenizer in [parent_tokenizer, diffusion_tokenizer]:
        assert tokenizer.convert_tokens_to_ids("<|im_end|>") == IM_END_ID

    for prompt in prompts:
        parent_ids = parent_tokenizer(prompt)["input_ids"]
        diffusion_ids = diffusion_tokenizer(prompt)["input_ids"]
        assert parent_ids == diffusion_ids, "the two tokenizers encode the prompt differently"
    print("OK: both tokenizers give the same token ids for every prompt")


def check_chat_templates(parent_tokenizer, diffusion_tokenizer, user_message):
    """With our own system prompt both templates must render the same text."""
    parent_text = build_prompt(parent_tokenizer, user_message)
    diffusion_text = build_prompt(diffusion_tokenizer, user_message)
    assert parent_text == diffusion_text, "the two chat templates render different prompts"
    print("OK: both chat templates render the same prompt")


def find_problems(answer, kind):
    """Return a list of warnings for one answer."""
    warnings = []
    if answer["response"].strip() == "":
        warnings.append("empty answer")
    if not answer["finished"]:
        warnings.append("cut at the token limit")
    if kind == "gsm8k" and find_last_boxed(answer["response"]) is None:
        warnings.append("no \\boxed{}")
    if kind == "humaneval" and "```" not in answer["response"]:
        warnings.append("no code block")
    return warnings


def main():
    config = load_config()
    set_seed(config["seed"])
    max_new_tokens = config["generation"]["max_new_tokens"]

    gsm8k = read_jsonl(config["data"]["gsm8k_file"])[:3]
    humaneval = read_jsonl(config["data"]["humaneval_file"])[:2]

    parent, parent_tokenizer = load_model(config["models"]["parent"], config["device"], config["dtype"])
    diffusion, diffusion_tokenizer = load_model(
        config["models"]["diffusion"], config["device"], config["dtype"], trust_remote_code=True
    )

    # the five prompts, always built with the parent's tokenizer
    items = []
    for problem in gsm8k:
        user_message = gsm8k_message(problem["question"])
        items.append({"kind": "gsm8k", "gold": problem["gold"], "user_message": user_message})
    for problem in humaneval:
        user_message = humaneval_message(problem["prompt"])
        items.append({"kind": "humaneval", "task_id": problem["task_id"], "user_message": user_message})
    for item in items:
        item["prompt"] = build_prompt(parent_tokenizer, item["user_message"])

    check_chat_templates(parent_tokenizer, diffusion_tokenizer, items[0]["user_message"])
    check_tokenizers(parent_tokenizer, diffusion_tokenizer, [item["prompt"] for item in items])

    prompts = [item["prompt"] for item in items]
    parent_answers, _ = generate_parent(parent, parent_tokenizer, prompts, max_new_tokens, batch_size=len(prompts))

    diffusion_answers = []
    for prompt in prompts:
        answer = generate_diffusion(
            diffusion,
            diffusion_tokenizer,
            prompt,
            max_new_tokens,
            threshold=config["diffusion"]["threshold"],
            block_size=config["diffusion"]["block_size"],
            small_block_size=config["diffusion"]["small_block_size"],
        )
        diffusion_answers.append(answer)

    report = []
    for item, parent_answer, diffusion_answer in zip(items, parent_answers, diffusion_answers):
        for model_name, answer in [("parent", parent_answer), ("diffusion", diffusion_answer)]:
            entry = {"kind": item["kind"], "model": model_name, **answer}
            entry["warnings"] = find_problems(answer, item["kind"])
            if item["kind"] == "gsm8k":
                entry["gold"] = item["gold"]
                entry["predicted"] = extract_gsm8k_answer(answer["response"])
                entry["correct"] = is_correct(entry["predicted"], item["gold"])
            report.append(entry)

            print("=" * 80)
            print(f"[{item['kind']}] {model_name}: {answer['n_tokens']} tokens, warnings: {entry['warnings']}")
            if item["kind"] == "gsm8k":
                print(f"gold {entry['gold']}, predicted {entry['predicted']}, correct {entry['correct']}")
            print("-" * 80)
            print(answer["response"])

    write_json(f"{config['results_dir']}/sanity_check.json", {"config": config, "prompts": prompts, "answers": report})
    n_warnings = sum(len(entry["warnings"]) for entry in report)
    print("=" * 80)
    print(f"{n_warnings} warnings in {len(report)} answers; saved to {config['results_dir']}/sanity_check.json")


if __name__ == "__main__":
    main()
