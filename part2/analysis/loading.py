"""Get a trained run back: download its weights from wandb and put them into a freshly built model + readout.

A run uploads one artifact, "<run name>-weights", with `lora/` (the adapter) and `readout.pt` (see Trainer.save).
"""

from pathlib import Path

import torch
from peft import load_peft_weights, set_peft_model_state_dict

from part2.training.model import load_model


def download_from_wandb(run_name, project="part2-decisions", entity=None, root="artifacts", alias="latest"):
    """Directory with the weights of a run. entity=None is the logged in user's default."""
    import wandb
    path = f"{entity + '/' if entity else ''}{project}/{run_name}-weights:{alias}"
    return Path(wandb.Api().artifact(path, type="model").download(root=str(Path(root) / run_name)))


def load_weights(model, readout, weights_dir):
    """Copy the saved LoRA adapter and readout state into a model made by load_model."""
    weights_dir = Path(weights_dir)
    result = set_peft_model_state_dict(model, load_peft_weights(str(weights_dir / "lora"), device="cpu"))
    assert not getattr(result, "unexpected_keys", None), f"adapter keys that do not fit: {result.unexpected_keys[:3]}"
    device = next(model.parameters()).device
    readout.load_state_dict(torch.load(weights_dir / "readout.pt", map_location=device))
    return model.eval(), readout.eval()


def load_trained(readout_name, model_name, weights_dir, device="cuda", dtype=torch.float16, attn_implementation=None):
    """(model, readout) of a trained run. attn_implementation="eager" to read attention weights."""
    model, readout, _ = load_model(readout_name, model_name, device, dtype, gradient_checkpointing=False,
                                   attn_implementation=attn_implementation)
    return load_weights(model, readout, weights_dir)
