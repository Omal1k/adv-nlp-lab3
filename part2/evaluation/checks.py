"""Part 2, step 4: the tests of the readouts, on the real Qwen3-0.6B and the trained weights.

    python -m part2.evaluation.checks --weights-root weights      # -> results/part2/checks.json

    r3_packed_vs_separate   the packed R3 pass gives the log-probabilities of K separate calls (query + one question,
                            plain causal attention, positions 0..n), max |difference| < 1e-3, in fp32
    r3_reversal             R3 gives the same distribution when the options are reversed (order-invariant by
                            construction; a difference beyond fp16 rounding points to a mask or position bug)
    heldout_names           no held-out intent name is an option of any training item (exact match)
    gradients               fp16 backbone + fp32 LoRA / head + GradScaler: every lora_B and head weight has a finite
                            non-zero gradient at the first step the scaler does not skip, every lora_A at the step after

The same functions run on a tiny random model in tests/test_part2_checks.py.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from part2.analysis.loading import load_weights
from part2.data import Banking77, MixedTrain, TypedDecisions
from part2.data.banking77 import UNSEEN_LABELS
from part2.evaluation.collect import MODEL, find_weights, reversed_sample
from part2.training.model import load_model
from part2.training.trainer import TrainConfig, Trainer

OUT_FILE = Path("results/part2/checks.json")
PACKED_TOLERANCE = 1e-3


def r3_log_pi(z):
    """log pi_k = log sigmoid(z_k) - log sum_j sigmoid(z_j)."""
    log_p = F.logsigmoid(z.double())
    return log_p - log_p.logsumexp(-1, keepdim=True)


@torch.no_grad()
def r3_separate_scores(model, readout, sample):
    """z_k of every option from its own call: query + question k alone, the model's own causal mask."""
    scores = []
    for option in sample["options"]:
        ids, _, _, ends = readout.encode({**sample, "options": [option]})
        logits = model(input_ids=torch.tensor([ids], device=next(model.parameters()).device)).logits[0, ends[0]]
        scores.append(logits[readout.yes].float() - logits[readout.no].float())
    return torch.stack(scores)


@torch.no_grad()
def r3_packed_vs_separate(model, readout, samples):
    """Max |log pi packed - log pi separate| over the samples and options."""
    worst = 0.0
    for sample in samples:
        packed = r3_log_pi(readout.option_logits(model, [sample])[0])
        separate = r3_log_pi(r3_separate_scores(model, readout, sample))
        worst = max(worst, (packed - separate).abs().max().item())
    return {"max_abs_diff_log_pi": worst, "n_samples": len(samples), "tolerance": PACKED_TOLERANCE,
            "passed": worst < PACKED_TOLERANCE}


@torch.no_grad()
def r3_reversal(model, readout, samples, batch_size=16):
    """Max |pi(original)_k - pi(reversed)_k| with k followed through the reversal, and the share of changed answers."""
    worst_p, worst_log, changed = 0.0, 0.0, 0
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        log_pi = r3_log_pi(readout.option_logits(model, batch))
        log_pi_rev = r3_log_pi(readout.option_logits(model, [reversed_sample(s) for s in batch]))
        for row, s in enumerate(batch):
            k = len(s["options"])
            a, b = log_pi[row, :k], log_pi_rev[row, :k].flip(0)
            worst_p = max(worst_p, (a.exp() - b.exp()).abs().max().item())
            worst_log = max(worst_log, (a - b).abs().max().item())
            changed += int(a.argmax() != b.argmax())
    return {"max_abs_diff_pi": worst_p, "max_abs_diff_log_pi": worst_log, "answers_changed": changed,
            "n_samples": len(samples)}


def heldout_names(train_samples, heldout=UNSEEN_LABELS):
    """Held-out intent names found among the option names of the training items (exact match)."""
    names = {o["name"] for s in train_samples for o in s["options"]}
    found = sorted(set(heldout) & names)
    return {"heldout_names_in_training_options": found, "n_training_items": len(train_samples),
            "n_distinct_training_options": len(names), "passed": not found}


def gradients(model, readout, batches, config=None):
    """Steps of fp16 training through the Trainer's own optimizer, autocast and grad scaler; per step, after
    unscaling, which trainable weights have a finite non-zero gradient. Checks lora_B and the head at the first step
    the scaler does not skip, and lora_A at the next step the scaler does not skip either (a skipped step has
    overflowed, non-finite gradients by definition, so it says nothing about whether a gradient reaches a weight)."""
    trainer = Trainer(model, readout, config or TrainConfig(), logger=None)
    optimizer = trainer.make_optimizer()
    scaler = torch.amp.GradScaler(trainer.device.type, enabled=trainer.use_amp)
    groups = {"lora_A": [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_A" in n],
              "lora_B": [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n],
              "head": [(f"readout.{n}", p) for n, p in readout.named_parameters()]}
    ok = lambda p: p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0)

    model.train()
    steps = []
    for batch in batches:
        with trainer.autocast():
            loss = readout.loss(model, batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        record = {group: [n for n, p in params if not ok(p)] for group, params in groups.items()}
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = trainer.use_amp and scaler.get_scale() < scale
        steps.append({"loss": loss.item(), "skipped": bool(skipped), "scale": scale,
                      "bad": {group: names[:5] for group, names in record.items()},
                      "n_bad": {group: len(names) for group, names in record.items()}})
        optimizer.zero_grad(set_to_none=True)

    unskipped = [i for i, s in enumerate(steps) if not s["skipped"]]
    result = {"n_params": {group: len(params) for group, params in groups.items()}, "steps": steps,
              "unskipped_steps": unskipped}
    if len(unskipped) < 2:
        result["passed"] = False
        return result
    first, after = unskipped[:2]
    result["lora_B_and_head_at_first"] = steps[first]["n_bad"]["lora_B"] == 0 and steps[first]["n_bad"]["head"] == 0
    result["lora_A_at_first"] = steps[first]["n_bad"]["lora_A"] == 0  # lora_B starts non-zero in add_lora
    result["lora_A_at_next"] = steps[after]["n_bad"]["lora_A"] == 0
    result["passed"] = result["lora_B_and_head_at_first"] and result["lora_A_at_next"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--n-packed", type=int, default=50)
    parser.add_argument("--n-reversal", type=int, default=500)
    parser.add_argument("--grad-steps", type=int, default=16)
    parser.add_argument("--only", choices=["gradients"], help="run only these checks, merging into an existing --out")
    parser.add_argument("--out", default=str(OUT_FILE))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = torch.float16 if device == "cuda" else torch.float32
    banking, decisions = Banking77(), TypedDecisions()
    test = banking.load("test_seen")[:args.n_packed // 2] + banking.load("test_unseen")[:args.n_packed // 4] \
        + decisions.load("test")[:args.n_packed // 4]
    out = Path(args.out)
    results = json.loads(out.read_text()) if args.only and out.exists() else {}
    results["device"] = torch.cuda.get_device_name() if device == "cuda" else device

    train = MixedTrain().load("train")
    if args.only == "gradients":
        return run_gradients(results, train, args, device, half, out)
    results["heldout_names"] = heldout_names(train + banking.load("val"))
    print("heldout_names", results["heldout_names"]["passed"], flush=True)

    weights = find_weights(args.weights_root, "r3_yes_no")
    model, readout, _ = load_model("r3_yes_no", MODEL, device, torch.float32, gradient_checkpointing=False)
    model, readout = load_weights(model, readout, weights)
    results["r3_packed_vs_separate_fp32"] = r3_packed_vs_separate(model, readout, test)
    print("r3_packed_vs_separate", results["r3_packed_vs_separate_fp32"], flush=True)
    del model

    model, readout, _ = load_model("r3_yes_no", MODEL, device, half, gradient_checkpointing=False)
    model, readout = load_weights(model, readout, weights)
    reversal_samples = banking.load("test_seen")[:args.n_reversal // 2] + banking.load("test_unseen")[:args.n_reversal // 2]
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        results[f"r3_reversal_{str(half).split('.')[-1]}"] = r3_reversal(model, readout, reversal_samples)
    print("r3_reversal", results[f"r3_reversal_{str(half).split('.')[-1]}"], flush=True)
    del model

    run_gradients(results, train, args, device, half, out)


def run_gradients(results, train, args, device, half, out):
    config = TrainConfig()
    batches = [train[i:i + config.micro_batch_size] for i in range(0, args.grad_steps * config.micro_batch_size,
                                                                     config.micro_batch_size)]
    results["gradients"] = {}
    for name in ("r1_marker", "r2_causal", "r3_yes_no"):  # fresh adapters and heads, as at the start of training
        model, readout, _ = load_model(name, MODEL, device, half, gradient_checkpointing=True, seed=config.seed)
        g = gradients(model, readout, batches, config)
        results["gradients"][name] = g
        print("gradients", name, g["passed"], [s["skipped"] for s in g["steps"]], flush=True)
        del model, readout
        if device == "cuda":
            torch.cuda.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
