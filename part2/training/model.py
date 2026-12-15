"""Load a backbone with LoRA and build its readout.

Precision (a T4 has no bf16): backbone weights in fp16, LoRA weights, the readout head and the softmax in fp32;
training runs under fp16 autocast with a grad scaler (see trainer.py).
"""

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from part2.training.r0_letters import R0LettersReadout
from part2.training.lora import add_lora
from part2.training.r1_marker import R1MarkerReadout
from part2.training.r2_causal import R2CausalReadout
from part2.training.r3_yes_no import R3YesNoReadout

READOUTS = ("r0_letters", "r1_marker", "r2_causal", "r3_yes_no")


def load_model(readout, model_name, device="cuda", dtype=torch.float16, gradient_checkpointing=True, seed=1234,
               attn_implementation=None, lora=True):
    """Returns (model with LoRA, readout, tokenizer).

    lora=False returns the bare backbone. R0 is evaluated this way: add_lora starts lora_B at random, not at zero,
    so a fresh adapter already changes the model, and an untrained R0 must see the pretrained weights only.

    attn_implementation="eager" is needed to read the attention weights (analysis); None keeps the default (sdpa).

    r0_letters and r3_yes_no need the language model head (logits of answer tokens), r1_marker and r2_causal a bare transformer.
    """
    assert readout in READOUTS, f"readout must be one of {READOUTS}"
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    auto = AutoModelForCausalLM if readout in ("r0_letters", "r3_yes_no") else AutoModel
    backbone = auto.from_pretrained(model_name, torch_dtype=dtype, attn_implementation=attn_implementation).to(device)
    backbone.config.use_cache = False

    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()

    model = add_lora(backbone, seed=seed) if lora else backbone.eval()  # adapters in fp32
    hidden_size = backbone.config.hidden_size
    if readout == "r0_letters":
        head = R0LettersReadout(tokenizer)
    elif readout == "r1_marker":
        head = R1MarkerReadout(tokenizer, hidden_size)
    elif readout == "r3_yes_no":
        head = R3YesNoReadout(tokenizer)
    else:
        head = R2CausalReadout(tokenizer, hidden_size)
    return model, head.to(device), tokenizer
