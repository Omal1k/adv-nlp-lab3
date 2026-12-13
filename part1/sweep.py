"""Step 4: accuracy sweep of the diffusion model.

    python -m part1.sweep
    python -m part1.sweep --predictions-later

Every setting of config.yaml runs in batches of sampler.batch_size:
sweep.gsm8k on the 300 GSM8K problems, sweep.humaneval on HumanEval.
For every setting and dataset it writes to results/sweep/:
    <setting>_<dataset>.jsonl          one row per problem
    <setting>_<dataset>_summary.json   accuracy (or pass@1), answer statistics, time
A setting whose summary already exists is skipped, so a stopped run can be
continued.

The predictions of predictions.md must be written BEFORE the results are seen:
the script refuses to run while that file still contains "TODO", unless
--predictions-later is given. Every summary records whether the predictions
were written when the run started.
"""

import argparse
from pathlib import Path

import torch

from part1.diffusion import run_diffusion, setting_name
from part1.evaluation import score_gsm8k, score_humaneval
from part1.models import count_parameters, load_model
from part1.prompts import build_prompt, gsm8k_message, humaneval_message
from part1.utils import load_config, read_jsonl, set_seed, write_json, write_jsonl


def predictions_written(path="predictions.md"):
    return "TODO" not in Path(path).read_text()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions-later",
        action="store_true",
        help="run although predictions.md still contains TODO; write them before looking at the results",
    )
    args = parser.parse_args()
    written = predictions_written()
    if not written and not args.predictions_later:
        raise SystemExit("Write your predictions in predictions.md before the sweep (it still contains TODO).")
    config = load_config()
    set_seed(config["seed"])
    sweep_dir = Path(config["results_dir"]) / "sweep"
    max_new_tokens = config["generation"]["max_new_tokens"]
    sampler_config = config["sampler"]
    batch_size = sampler_config["batch_size"]

    model, tokenizer = load_model(config["models"]["diffusion"], config["device"], config["dtype"], trust_remote_code=True)
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"

    gsm8k = read_jsonl(config["data"]["gsm8k_file"])
    humaneval = read_jsonl(config["data"]["humaneval_file"])
    datasets = {
        "gsm8k": (gsm8k, [build_prompt(tokenizer, gsm8k_message(p["question"])) for p in gsm8k]),
        "humaneval": (humaneval, [build_prompt(tokenizer, humaneval_message(p["prompt"])) for p in humaneval]),
    }

    for dataset_name in ["gsm8k", "humaneval"]:
        problems, prompts = datasets[dataset_name]
        for setting in config["sweep"][dataset_name]:
            name = f"{setting_name(setting)}_{dataset_name}"
            summary_path = sweep_dir / f"{name}_summary.json"
            if summary_path.exists():
                print(f"skip {name}: {summary_path} exists")
                continue

            answers, stats = run_diffusion(model, tokenizer, prompts, setting, batch_size, max_new_tokens, sampler_config)

            if dataset_name == "gsm8k":
                rows, summary = score_gsm8k(problems, answers)
                print(f"{name}: accuracy {summary['accuracy']:.3f} +- {summary['ci95_half_width']:.3f}")
            else:
                rows, summary = score_humaneval(
                    problems,
                    answers,
                    samples_path=sweep_dir / f"{name}_samples.jsonl",
                    problems_path=config["data"]["humaneval_file"],
                )
                print(f"{name}: pass@1 {summary['pass@1']:.3f}")

            summary.update({
                "setting": setting,
                "name": setting_name(setting),
                "dataset": dataset_name,
                "batch_size": batch_size,
                "forward_calls": stats["forward_calls"],
                "run_seconds": stats["seconds"],
                "gpu": gpu,
                "model": config["models"]["diffusion"],
                "n_parameters": count_parameters(model),
                "predictions_written_before_run": written,
            })
            write_jsonl(sweep_dir / f"{name}.jsonl", rows)
            write_json(summary_path, summary)


if __name__ == "__main__":
    main()
