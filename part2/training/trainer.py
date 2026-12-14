"""One epoch of training with plain PyTorch.

Loss: cross entropy of the readout's option logits against the golden option (readout.loss).
Trained: the LoRA weights (fp32) and whatever the readout owns, e.g. the marker head w (fp32).
Precision: backbone fp16, fp16 autocast + GradScaler on CUDA (no autocast, no scaler elsewhere).
The learning rate warms up linearly and decays with a cosine to 0.
"""

import dataclasses
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from part2.training.metrics import evaluate


@dataclass
class TrainConfig:
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    lr_lora: float = 1e-4
    lr_head: float = 1e-3
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    eval_subset: int = 500
    eval_at_start: bool = True
    eval_batch_size: int = 16
    seed: int = 1234


def subsample(samples, reordered, n, seed):
    """n random samples (fixed by the seed) and their reordered copies."""
    if n is None or n >= len(samples):
        return samples, reordered
    chosen = random.Random(seed).sample(samples, n)
    ids = {s["id"] for s in chosen}
    return chosen, [s for s in reordered if s["meta"]["reorder_of"] in ids]


class Trainer:
    def __init__(self, model, readout, config, logger, out_dir=None):
        self.model, self.readout, self.config, self.logger = model, readout, config, logger
        self.out_dir = Path(out_dir) if out_dir else None
        self.device = next(model.parameters()).device
        self.use_amp = self.device.type == "cuda"
        self.lora_params = [p for p in model.parameters() if p.requires_grad]
        self.head_params = list(readout.parameters())
        for p in self.lora_params + self.head_params:
            assert p.dtype == torch.float32, "trainable weights must be fp32 (the grad scaler refuses fp16 grads)"

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)

    def make_optimizer(self):
        groups = [{"params": self.lora_params, "lr": self.config.lr_lora}]
        if self.head_params:
            groups.append({"params": self.head_params, "lr": self.config.lr_head})
        return torch.optim.AdamW(groups, weight_decay=0.0)

    def make_scheduler(self, optimizer, n_steps):
        warmup = max(1, int(n_steps * self.config.warmup_ratio))

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def evaluate_sets(self, sets, prefix, step, n=None):
        """sets: name -> (samples, reordered copies). Logs and returns {name: metrics}."""
        results = {}
        for name, (samples, reordered) in sets.items():
            samples, reordered = subsample(samples, reordered, n, self.config.seed)
            with self.autocast():
                results[name] = evaluate(self.readout, self.model, samples, reordered, self.config.eval_batch_size)
            self.logger.log_eval(f"{prefix}/{name}", step, results[name])
        return results

    def train(self, train_samples, val_sets, test_sets=None):
        """One pass over train_samples. Returns {"val": ..., "test": ...} metrics of the final model."""
        cfg = self.config
        samples = list(train_samples)
        random.Random(cfg.seed).shuffle(samples)
        micro = [samples[i:i + cfg.micro_batch_size] for i in range(0, len(samples), cfg.micro_batch_size)]
        groups = [micro[i:i + cfg.grad_accum_steps] for i in range(0, len(micro), cfg.grad_accum_steps)]

        optimizer = self.make_optimizer()
        scheduler = self.make_scheduler(optimizer, len(groups))
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        if cfg.eval_at_start:
            self.evaluate_sets(val_sets, "val", 0, cfg.eval_subset)
        self.model.train()
        seen = 0
        for step, group in enumerate(tqdm(groups, desc="train"), start=1):
            total = 0.0
            for batch in group:
                with self.autocast():
                    loss = self.readout.loss(self.model, batch) / len(group)
                scaler.scale(loss).backward()
                total += loss.item()
                seen += len(batch)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.lora_params + self.head_params, cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if step % cfg.log_every == 0 or step == len(groups):
                self.logger.log_train(step, loss=total, grad_norm=grad_norm.item(), samples=seen,
                                      lr_lora=scheduler.get_last_lr()[0], loss_scale=scaler.get_scale())
            if cfg.eval_every and step % cfg.eval_every == 0 and step < len(groups):
                self.evaluate_sets(val_sets, "val", step, cfg.eval_subset)
                self.model.train()

        step = len(groups)
        final = {"val": self.evaluate_sets(val_sets, "val", step)}  # the full val sets
        if test_sets:
            final["test"] = self.evaluate_sets(test_sets, "test", step)
        self.save()
        return final

    def save(self):
        """Save the LoRA adapter and the readout to out_dir and upload them to the logger (wandb) as the run's model."""
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(self.out_dir / "lora")
        torch.save(self.readout.state_dict(), self.out_dir / "readout.pt")
        self.logger.log_model(self.out_dir, metadata={"config": dataclasses.asdict(self.config)})
