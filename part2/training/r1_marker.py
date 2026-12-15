"""One pass over `query <box_start> option 1 <box_end> <box_start> option 2 <box_end> ...`, one score per option.

Attention: the query only sees itself (causally, like in the pretrained model); every option token sees the
whole query and all the options, before and after it (bidirectional). The hidden state of the <box_end> marker
of option k is h_k, and its score is z_k = w^T h_k with a learned vector w.

The model is a bare transformer (AutoModel, no lm head), e.g. a Qwen2.5 model whose vocabulary has the
<|box_start|> and <|box_end|> tokens.
"""

import torch

from part2.data.base import render_option
from part2.training.base import Readout, special_token_id

BOX_START = "<|box_start|>"
BOX_END = "<|box_end|>"


class R1MarkerReadout(Readout):
    def __init__(self, tokenizer, hidden_size, init_std=0.02):
        super().__init__(tokenizer)
        self.box_start = special_token_id(tokenizer, BOX_START)
        self.box_end = special_token_id(tokenizer, BOX_END)
        self.w = torch.nn.Linear(hidden_size, 1, bias=False)
        torch.nn.init.normal_(self.w.weight, std=init_std)

    def encode(self, sample):
        """(token ids, number of query tokens, position of the <box_end> of every option)."""
        encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
        ids = encode(f"{sample['context']}\n\n{sample['question']}\n\n")
        n_query = len(ids)
        ends = []
        for option in sample["options"]:
            ids += [self.box_start] + encode(render_option(option)) + [self.box_end]
            ends.append(len(ids) - 1)
        return ids, n_query, ends

    def prefill_length(self, sample):
        return len(self.encode(sample)[0])

    @staticmethod
    def attention_mask(lengths, n_queries, width, dtype, device):
        """[batch, 1, width, width] additive mask: 0 where attention is allowed, -inf where not."""
        positions = torch.arange(width, device=device)
        lengths, n_queries = lengths.view(-1, 1, 1), n_queries.view(-1, 1, 1)
        row, col = positions.view(1, -1, 1), positions.view(1, 1, -1)
        query_row = row < n_queries
        allowed = torch.where(query_row, col <= row, col < lengths)  # query: causal; options: everything
        allowed &= (row < lengths) & (col < lengths)                  # no padding
        allowed |= (row >= lengths) & (row == col)                    # a padding row looks at itself (no NaN)
        mask = torch.zeros(allowed.shape, dtype=dtype, device=device)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)

    def option_logits(self, model, samples):
        encoded = [self.encode(s) for s in samples]
        device = self.w.weight.device
        lengths = torch.tensor([len(ids) for ids, _, _ in encoded], device=device)
        n_queries = torch.tensor([n for _, n, _ in encoded], device=device)
        width = int(lengths.max())

        input_ids = torch.full((len(samples), width), self.tokenizer.pad_token_id or 0, device=device)
        for i, (ids, _, _) in enumerate(encoded):
            input_ids[i, :len(ids)] = torch.tensor(ids, device=device)
        dtype = next(model.parameters()).dtype
        mask = self.attention_mask(lengths, n_queries, width, dtype, device)
        position_ids = torch.arange(width, device=device).expand(len(samples), -1)

        hidden = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids).last_hidden_state

        n_options = max(len(ends) for _, _, ends in encoded)
        ends = torch.tensor([e + [e[0]] * (n_options - len(e)) for _, _, e in encoded], device=device)
        valid = torch.tensor([[k < len(e) for k in range(n_options)] for _, _, e in encoded], device=device)
        h = hidden.gather(1, ends.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))  # [batch, options, hidden]
        with torch.autocast(device_type=h.device.type, enabled=False):  # the head stays in fp32 under autocast
            z = self.w(h.float()).squeeze(-1)
        return z.masked_fill(~valid, float("-inf"))
