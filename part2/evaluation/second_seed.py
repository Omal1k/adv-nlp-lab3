"""Part 2, step 5d: retrain the two trained readouts closest in held-out accuracy with a second seed, and evaluate them.

    python -m part2.evaluation.second_seed --seed 4321                       # the pair from results/part2/report.json
    python -m part2.evaluation.second_seed --seed 4321 --readouts r1_marker r3_yes_no

Same data, LoRA setup, schedule and number of steps as the first runs (TrainConfig defaults, one epoch over the
mixed train set); only the seed changes, the same one for both readouts. The seed sets the LoRA and head
initialisation and the order of the training items. No wandb, no evaluation during training: the weights go to
results/part2/runs/<readout>-seed<seed>/ and are then evaluated by part2.evaluation.collect like the first runs.
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from part2.data import MixedTrain
from part2.evaluation.collect import MODEL, OUT_DIR, collect, eval_sets
from part2.training.model import load_model
from part2.training.trainer import TrainConfig, Trainer

RUNS_DIR = Path("results/part2/runs")
REPORT = Path("results/part2/report.json")


class NullLogger:
    def log_train(self, step, **values):
        if step % 50 == 0:
            print(f"step {step}: " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()), flush=True)

    def log_eval(self, prefix, step, results):
        pass

    def log_model(self, path, metadata=None):
        pass


def train(readout, seed, device, max_train_samples=None, runs_dir=RUNS_DIR):
    config = TrainConfig(seed=seed, eval_every=0, eval_at_start=False)
    model, head, _ = load_model(readout, MODEL, device, torch.float16 if device == "cuda" else torch.float32,
                                gradient_checkpointing=True, seed=seed)
    out_dir = Path(runs_dir) / f"{readout}-seed{seed}"
    start = time.time()
    Trainer(model, head, config, NullLogger(), out_dir=out_dir).train(MixedTrain().load("train")[:max_train_samples], val_sets={})
    seconds = time.time() - start
    (out_dir / "train.json").write_text(json.dumps({
        "readout": readout, "seed": seed, "seconds": round(seconds, 1), "config": dataclasses.asdict(config),
        "device": torch.cuda.get_device_name() if device == "cuda" else device}, indent=1))
    print(f"{readout} seed {seed}: trained in {seconds / 60:.1f} min", flush=True)
    del model, head
    if device == "cuda":
        torch.cuda.empty_cache()
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--readouts", nargs=2, default=None, help="default: the closest pair in report.json")
    args = parser.parse_args()
    readouts = args.readouts or json.loads(REPORT.read_text())["closest_in_heldout_accuracy"]["readouts"]
    print("retraining", readouts, "with seed", args.seed, flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = eval_sets()
    for readout in readouts:
        weights = train(readout, args.seed, device)
        collect(readout, weights, f"{readout}-seed{args.seed}", sets, 16, device,
                torch.float16 if device == "cuda" else torch.float32, OUT_DIR)


if __name__ == "__main__":
    main()
