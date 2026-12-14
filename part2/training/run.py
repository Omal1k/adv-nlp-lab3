"""Train one readout for one epoch on the mixed train set, then evaluate on val and test.

    python -m part2.training.run --readout r0_letters --model Qwen/Qwen3-0.6B
    python -m part2.training.run --readout r1_marker --model Qwen/Qwen3-0.6B
    python -m part2.training.run --readout r2_causal --model Qwen/Qwen3-0.6B
    python -m part2.training.run --readout r3_yes_no --model Qwen/Qwen3-0.6B

Needs the data built first: python -m part2.data.build
"""

import argparse
import dataclasses
import json

import torch

from part2.data import Banking77, MixedTrain, TypedDecisions
from part2.training.model import READOUTS, load_model
from part2.training.trainer import TrainConfig, Trainer
from part2.training.wandb_logger import WandbLogger


def load_eval_sets():
    banking, decisions = Banking77(), TypedDecisions()
    pair = lambda ds, split: (ds.load(split), ds.load(f"{split}_reordered"))
    val = {"banking77": pair(banking, "val"), "typed_decisions": pair(decisions, "val")}
    test = {"banking77_seen": pair(banking, "test_seen"), "banking77_unseen": pair(banking, "test_unseen"),
            "typed_decisions": pair(decisions, "test")}
    return val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readout", choices=READOUTS, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out-dir", default="results/part2")
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--max-train-samples", type=int, default=None, help="for a quick test")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    for field in dataclasses.fields(TrainConfig):
        if field.type in (int, float):
            parser.add_argument(f"--{field.name.replace('_', '-')}", type=field.type, default=field.default)
    args = parser.parse_args()
    config = TrainConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig) if hasattr(args, f.name)})
    run_name = args.run_name or f"{args.readout}-{args.model.split('/')[-1]}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, readout, _ = load_model(args.readout, args.model, device,
                                   dtype=torch.float16 if device == "cuda" else torch.float32,
                                   gradient_checkpointing=not args.no_gradient_checkpointing, seed=config.seed)
    train = MixedTrain().load("train")[:args.max_train_samples]
    val_sets, test_sets = load_eval_sets()

    logger = WandbLogger(run_name=run_name, mode=args.wandb_mode,
                         config={"readout": args.readout, "model": args.model, **dataclasses.asdict(config)})
    final = Trainer(model, readout, config, logger, out_dir=f"{args.out_dir}/{run_name}").train(train, val_sets, test_sets)
    logger.finish()
    print(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
