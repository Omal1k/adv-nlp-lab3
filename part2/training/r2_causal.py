"""Plain causal pass over `query <box_start> option 1 <box_end> ... <box_start> option K <box_end> <fim_suffix>`.

Attention is the model's own causal mask, nothing custom: option k sees the query and the options before it.
The query vector comes from the very last token, <|fim_suffix|>, which has seen everything:

    q   = W_q h_q + b_q       h_q: hidden state of the <|fim_suffix|> token
    k_k = W_k h_k + b_k       h_k: hidden state of the <|box_end|> token of option k
    z_k = q . k_k / sqrt(d)   d = 256, so the scores are divided by 16

W_q and W_k map the hidden size to d = 256 (fp32, as the rest of the head). The model is a bare transformer
(AutoModel, no lm head) whose vocabulary has <|box_start|>, <|box_end|> and <|fim_suffix|>, e.g. Qwen.
"""

import math

import torch

from part2.data.base import render_option
from part2.training.base import Readout, special_token_id
from part2.training.r1_marker import BOX_END, BOX_START

QUERY_TOKEN = "<|fim_suffix|>"


class R2CausalReadout(Readout):
    def __init__(self, tokenizer, hidden_size, dim=256, init_std=0.01):
        super().__init__(tokenizer)
        self.box_start = special_token_id(tokenizer, BOX_START)
        self.box_end = special_token_id(tokenizer, BOX_END)
        self.query_token = special_token_id(tokenizer, QUERY_TOKEN)
        self.dim = dim
        self.query_proj = torch.nn.Linear(hidden_size, dim)  # W_q, b_q
        self.key_proj = torch.nn.Linear(hidden_size, dim)    # W_k, b_k
        for layer in (self.query_proj, self.key_proj):
            torch.nn.init.normal_(layer.weight, std=init_std)
            torch.nn.init.zeros_(layer.bias)

    def encode(self, sample):
        """(token ids, position of the <box_end> of every option); the last token is the query token."""
        encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
        ids = encode(f"{sample['context']}\n\n{sample['question']}\n\n")
        ends = []
        for option in sample["options"]:
            ids += [self.box_start] + encode(render_option(option)) + [self.box_end]
            ends.append(len(ids) - 1)
        return ids + [self.query_token], ends

    def prefill_length(self, sample):
        return len(self.encode(sample)[0])

    def hidden_states(self, model, samples):
        """(h_q [batch, hidden], h_k [batch, max options, hidden], valid [batch, max options])."""
        encoded = [self.encode(s) for s in samples]
        device = self.query_proj.weight.device
        width = max(len(ids) for ids, _ in encoded)
        input_ids = torch.full((len(samples), width), self.tokenizer.pad_token_id or 0, device=device)
        attention_mask = torch.zeros((len(samples), width), dtype=torch.long, device=device)
        for i, (ids, _) in enumerate(encoded):  # right padding: the causal mask never lets a real token see it
            input_ids[i, :len(ids)] = torch.tensor(ids, device=device)
            attention_mask[i, :len(ids)] = 1
        hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        last = torch.tensor([len(ids) - 1 for ids, _ in encoded], device=device)
        h_q = hidden[torch.arange(len(samples), device=device), last]
        n_options = max(len(ends) for _, ends in encoded)
        ends = torch.tensor([e + [e[0]] * (n_options - len(e)) for _, e in encoded], device=device)
        valid = torch.tensor([[k < len(e) for k in range(n_options)] for _, e in encoded], device=device)
        h_k = hidden.gather(1, ends.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        return h_q, h_k, valid

    def option_logits(self, model, samples):
        h_q, h_k, valid = self.hidden_states(model, samples)
        with torch.autocast(device_type=h_q.device.type, enabled=False):  # the head stays in fp32 under autocast
            q = self.query_proj(h_q.float())                                   # [batch, dim]
            k = self.key_proj(h_k.float())                                     # [batch, options, dim]
            z = (k @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.dim)
        return z.masked_fill(~valid, float("-inf"))
