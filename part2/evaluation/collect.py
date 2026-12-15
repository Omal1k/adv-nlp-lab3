"""Run readouts over every evaluation set once and save their raw scores (the only GPU step of the evaluation).

    python -m part2.evaluation.collect --weights-root weights                 # R0, and R1-R3 found under weights/
    python -m part2.evaluation.collect --readouts r1_marker --weights-root results/part2/runs --tag seed4321
    python -m part2.evaluation.collect --device mps --out-dir results/part2/eval_mps --sets banking77_test_seen \
        banking77_test_unseen banking77_test_seen_shuffled banking77_test_unseen_shuffled   # for extras.py

Everything after this (temperatures, ECE, flip rate, tables, plots) is computed from the saved scores by
part2.evaluation.report, on a CPU.

Per run, results/part2/eval/<run>/:
    outputs.pt   {set name: {"ids", "answers", "types", "names", "logits" [n, max options] float32 with -inf for
                 missing options, "prefill" tokens per decision, "seconds", and for R0 "letter_mass"}}
    meta.json    readout, weights, trainable parameters, GPU, dtype, batch size, time of every set

R0 has no weights: it is the pretrained backbone without LoRA (see load_model). R1-R3 are the trained adapters and
heads, found as the directory with a `readout.pt` under --weights-root whose path names the readout (the
directories of the wandb artifacts, the unpacked zips or Trainer.save all work).
"""

import argparse
import json
import time
from pathlib import Path

import torch

from part2.analysis.loading import load_weights
from part2.data import Banking77, TypedDecisions, UAReviews
from part2.data.base import reorder_sample
from part2.training.metrics import group_of, pad_stack
from part2.training.model import READOUTS, load_model

MODEL = "Qwen/Qwen3-0.6B"
OUT_DIR = Path("results/part2/eval")


def reversed_sample(sample):
    """The same sample with its options in reverse order (for the flip rate)."""
    n = len(sample["options"])
    return reorder_sample(sample, list(range(n))[::-1], variant=0)


def eval_sets():
    """{set name: samples}. The validation sets fit the temperatures; the rest are reported."""
    banking, decisions = Banking77(), TypedDecisions()
    seen, unseen = banking.load("test_seen"), banking.load("test_unseen")
    return {
        "banking77_val": banking.load("val"),
        "typed_decisions_val": decisions.load("val"),
        "banking77_test_seen": seen,
        "banking77_test_unseen": unseen,
        "typed_decisions_test": decisions.load("test"),
        "uareviews_test": UAReviews().load("test"),
        "banking77_test_seen_reversed": [reversed_sample(s) for s in seen],
        "banking77_test_unseen_reversed": [reversed_sample(s) for s in unseen],
        # a second, random order of the same queries that also moves the answer (variant 2 of the saved reorderings)
        "banking77_test_seen_shuffled": shuffled(banking.load("test_seen_reordered")),
        "banking77_test_unseen_shuffled": shuffled(banking.load("test_unseen_reordered")),
    }


def shuffled(reordered):
    """The random reordering of every query: variant 2 of the saved reorderings (variant 1 is the reversal)."""
    return [s for s in reordered if s["meta"]["variant"] == 2]


def find_weights(root, readout):
    """The directory under `root` with a readout.pt whose path names the readout."""
    found = sorted(p.parent for p in Path(root).rglob("readout.pt") if readout in str(p.parent))
    if len(found) != 1:
        raise SystemExit(f"expected one weights directory for {readout} under {root}, found {found}")
    return found[0]


def trainable_parameters(model, readout):
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    head = sum(p.numel() for p in readout.parameters())
    return {"lora": lora, "head": head, "total": lora + head}


@torch.no_grad()
def run_set(model, readout, samples, batch_size, device):
    """Raw scores of `samples` in their order. Batches are built from samples of similar length (less padding)."""
    lengths = [readout.prefill_length(s) for s in samples]
    order = sorted(range(len(samples)), key=lambda i: lengths[i])
    logits, masses = [None] * len(samples), [None] * len(samples)
    autocast = torch.autocast(device_type=device, dtype=torch.float16, enabled=device in ("cuda", "mps"))
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        batch = [samples[i] for i in index]
        with autocast:
            if hasattr(readout, "option_logits_and_mass"):
                z, mass = readout.option_logits_and_mass(model, batch)
                mass = mass.float().cpu()
            else:
                z, mass = readout.option_logits(model, batch), None
        z = z.float().cpu()
        for row, i in enumerate(index):
            logits[i] = z[row:row + 1, :len(samples[i]["options"])]
            if mass is not None:
                masses[i] = float(mass[row])
    out = {
        "ids": [s["id"] for s in samples],
        "answers": [s["answer"] for s in samples],
        "types": [group_of(s) for s in samples],  # "choice" or "yes_no" (a Noul)
        "names": [[o["name"] for o in s["options"]] for s in samples],
        "logits": pad_stack(logits),
        "prefill": lengths,
    }
    if masses[0] is not None:
        out["letter_mass"] = masses
    return out


def collect(readout_name, weights, run_name, sets, batch_size, device, dtype, out_dir=OUT_DIR, limit=None):
    is_r0 = readout_name == "r0_letters"
    model, readout, _ = load_model(readout_name, MODEL, device, dtype, gradient_checkpointing=False, lora=not is_r0)
    if not is_r0:
        model, readout = load_weights(model, readout, weights)
    model.eval(), readout.eval()

    outputs, seconds = {}, {}
    for name, samples in sets.items():
        samples = samples[:limit] if limit else samples
        start = time.time()
        outputs[name] = run_set(model, readout, samples, batch_size, device)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds[name] = round(time.time() - start, 2)
        outputs[name]["seconds"] = seconds[name]
        print(f"[{run_name}] {name}: {len(samples)} samples in {seconds[name]:.1f} s", flush=True)

    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(outputs, run_dir / "outputs.pt")
    meta = {
        "run": run_name, "readout": readout_name, "model": MODEL, "weights": None if is_r0 else str(weights),
        "trainable_parameters": {"lora": 0, "head": 0, "total": 0} if is_r0 else trainable_parameters(model, readout),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "dtype": str(dtype), "batch_size": batch_size, "seconds": seconds, "limit": limit,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    del model, readout
    if device == "cuda":
        torch.cuda.empty_cache()
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readouts", nargs="+", default=list(READOUTS), choices=READOUTS)
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--tag", default="seed1234", help="run name suffix: <readout>-<tag>")
    parser.add_argument("--sets", nargs="+", default=None, help="a subset of the evaluation sets")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N samples of every set, for a quick check")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: cuda if available, else cpu)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    sets = eval_sets()
    if args.sets:
        sets = {name: sets[name] for name in args.sets}
    for readout in args.readouts:
        weights = None if readout == "r0_letters" else find_weights(args.weights_root, readout)
        run_name = "r0_letters" if readout == "r0_letters" else f"{readout}-{args.tag}"
        collect(readout, weights, run_name, sets, args.batch_size, device, dtype, args.out_dir, args.limit)


if __name__ == "__main__":
    main()
