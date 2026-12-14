"""Base class of all readouts: how a model's answer to a sample becomes one score per option.

A readout turns a batch of samples into option logits, shape [batch, max options] (-inf where a sample has
fewer options). Everything else follows from that: softmax gives the probabilities, argmax the prediction,
and the loss is a regular cross entropy against the correct option.

A readout is a torch Module: it owns whatever it trains besides the model (nothing for the letter readout,
a scoring vector for the marker readout), so `readout.parameters()` goes to the optimizer next to the LoRA ones.
"""

import torch
import torch.nn.functional as F


def is_yes_no(sample):
    """True for noul questions: the options are exactly yes / no."""
    return [o["name"] for o in sample["options"]] == ["yes", "no"]


def special_token_id(tokenizer, token):
    token_id = tokenizer.convert_tokens_to_ids(token)
    assert token_id is not None and token_id != tokenizer.unk_token_id, f"{token} is not in the vocabulary"
    return token_id


class Readout(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def option_logits(self, model, samples):
        """[len(samples), max options] logits, -inf for missing options. Keeps the autograd graph."""
        raise NotImplementedError

    def probabilities(self, model, samples):
        return self.option_logits(model, samples).softmax(-1)

    @torch.no_grad()
    def predict(self, model, samples):
        """Index of the most probable option of every sample."""
        return self.probabilities(model, samples).argmax(-1).tolist()

    def loss(self, model, samples):
        """Cross entropy over the options against the correct option."""
        logits = self.option_logits(model, samples)
        target = torch.tensor([s["answer"] for s in samples], device=logits.device)
        with torch.autocast(device_type=logits.device.type, enabled=False):  # softmax in fp32
            return F.cross_entropy(logits.float(), target)
