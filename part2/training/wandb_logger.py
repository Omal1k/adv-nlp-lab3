"""Weights & Biases logging of the train / val / test metrics.

Keys: train/<name>, val/<dataset>/<metric>, test/<dataset>/<metric> (see metrics.flatten for the group names).
The saved weights of a run (LoRA adapter + readout) are uploaded to the run as a "model" artifact.
mode "online" | "offline" | "disabled" (disabled needs no account and logs nothing).
"""

from part2.training.metrics import flatten


class WandbLogger:
    def __init__(self, project="part2-decisions", run_name=None, config=None, mode="online", dir=None):
        import wandb  # lazy: only needed when a run is logged
        self.wandb = wandb
        self.run_name = run_name
        self.run = wandb.init(project=project, name=run_name, config=config or {}, mode=mode, dir=dir)

    def log_train(self, step, **values):
        self.wandb.log({f"train/{k}": v for k, v in values.items()}, step=step)

    def log_eval(self, prefix, step, results):
        """`prefix` is e.g. "val/banking77"; `results` is what metrics.evaluate returns."""
        self.wandb.log(flatten(results, prefix=f"{prefix}/"), step=step)

    def log_model(self, path, metadata=None):
        """Upload the directory `path` (the saved LoRA adapter and readout) as the "model" artifact of this run."""
        name = f"{self.run_name or self.run.id}-weights"
        artifact = self.wandb.Artifact(name, type="model", metadata=metadata or {})
        artifact.add_dir(str(path))
        self.run.log_artifact(artifact)

    def finish(self):
        self.run.finish()
