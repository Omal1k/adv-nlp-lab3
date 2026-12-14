"""The LoRA setup shared by all readouts that train the model.

LoRA goes on the attention projections (q, k, v, o) and the mlp projections (gate, up, down), rank 16, alpha 32.
Usual LoRA starts with B = 0 so the model is unchanged at the start. Here both A and B start random:
A keeps peft's default (kaiming uniform), B is drawn from N(0, init_std^2).
"""

import torch
from peft import LoraConfig, get_peft_model

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RANK = 16
ALPHA = 32
INIT_STD = 0.02


def add_lora(model, rank=RANK, alpha=ALPHA, init_std=INIT_STD, seed=None):
    """Wrap `model` with LoRA adapters. Only the adapters are trainable; the base weights are frozen."""
    if seed is not None:
        torch.manual_seed(seed)
    config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=TARGET_MODULES, lora_dropout=0.0, bias="none")
    model = get_peft_model(model, config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, init_std)
    return model
