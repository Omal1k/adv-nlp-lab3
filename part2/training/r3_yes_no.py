"""Every option becomes its own yes / no question, all packed into one sequence: `query question_1 ... question_K`.

    question_k = "Proposed answer: <option k>\nIs the proposed answer correct? Answer Yes or No."  (inside the chat turn)

The state is read once. The mask lets a question see the query and itself only (causally), never the other
questions, and the position ids restart after the query for every question, so each question looks like
`query question_k` alone. The query only sees itself.

Score of option k: z_k = logit(Yes) - logit(No) at the last token of its question (the next token is the answer).
    p_k  = sigmoid(z_k)                 each question is judged on its own
    pi_k = p_k / sum_j p_j              softmax without the exp: the distribution over the options
Training: binary cross entropy on z_k, target 1 for the correct option and 0 for the others.

option_logits returns z_k. pi_k is monotone in z_k, so accuracy, MRR and the flip rate computed from z_k are those of pi_k.
The model needs its language model head (AutoModelForCausalLM); it is applied only at the last token of each question.
"""

import torch
import torch.nn.functional as F

from part2.data.base import render_option
from part2.training.base import Readout

YES, NO = "Yes", "No"
SENTINEL = "\u0000SPLIT\u0000"


class R3YesNoReadout(Readout):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        first_token = lambda text: tokenizer.encode(text, add_special_tokens=False)[0]
        self.yes, self.no = first_token(YES), first_token(NO)
        assert self.yes != self.no
        self.prefix, self.suffix = self.chat_parts()

    def chat_parts(self):
        """The text of the chat turn before and after the user message, so that query and question can be cut apart."""
        if not self.tokenizer.chat_template:
            return "", "\n"
        turn = self.tokenizer.apply_chat_template([{"role": "user", "content": SENTINEL}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        prefix, suffix = turn.split(SENTINEL)
        return prefix, suffix

    def encode(self, sample):
        """(ids, segment of every token, position id of every token, position of the last token of every question).

        Segment 0 is the query, segment k the question of option k.
        """
        encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
        query = encode(f"{self.prefix}{sample['context']}\n\n{sample['question']}\n\n")
        ids, segments, positions, ends = list(query), [0] * len(query), list(range(len(query))), []
        for k, option in enumerate(sample["options"], start=1):
            question = encode(f"Proposed answer: {render_option(option)}\n"
                              f"Is the proposed answer correct? Answer {YES} or {NO}.{self.suffix}")
            ids += question
            segments += [k] * len(question)
            positions += list(range(len(query), len(query) + len(question)))  # restart right after the query
            ends.append(len(ids) - 1)
        return ids, segments, positions, ends

    def prefill_length(self, sample):
        """Length of the packed sequence: the query once and the K questions."""
        return len(self.encode(sample)[0])

    @staticmethod
    def attention_mask(segments, dtype):
        """[batch, 1, T, T] additive mask from the segment of every token (-1 = padding).

        A token sees earlier tokens of the query and of its own segment; the query is segment 0, so its tokens see
        only the query. A padding token sees itself, to keep the softmax finite.
        """
        T = segments.shape[1]
        row, col = segments.unsqueeze(2), segments.unsqueeze(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=segments.device).tril()
        allowed = causal & (col >= 0) & (row >= 0) & ((col == 0) | (col == row))
        allowed |= (row < 0) & torch.eye(T, dtype=torch.bool, device=segments.device)
        mask = torch.zeros(allowed.shape, dtype=dtype, device=segments.device)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)

    def option_logits(self, model, samples):
        encoded = [self.encode(s) for s in samples]
        device = self.yes_no_device(model)
        width = max(len(ids) for ids, _, _, _ in encoded)
        input_ids = torch.full((len(samples), width), self.tokenizer.pad_token_id or 0, device=device)
        segments = torch.full((len(samples), width), -1, device=device)
        position_ids = torch.zeros((len(samples), width), dtype=torch.long, device=device)
        for i, (ids, seg, pos, _) in enumerate(encoded):
            input_ids[i, :len(ids)] = torch.tensor(ids, device=device)
            segments[i, :len(ids)] = torch.tensor(seg, device=device)
            position_ids[i, :len(ids)] = torch.tensor(pos, device=device)
        mask = self.attention_mask(segments, next(model.parameters()).dtype)

        # the language model head only where an answer is read: the union of the question ends of the batch
        keep = torch.tensor(sorted({e for _, _, _, ends in encoded for e in ends}), device=device)
        logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                       logits_to_keep=keep).logits.float()  # [batch, len(keep), vocab]

        n_options = max(len(ends) for _, _, _, ends in encoded)
        where = torch.tensor([[int((keep == e).nonzero()) for e in ends] + [0] * (n_options - len(ends))
                              for _, _, _, ends in encoded], device=device)
        valid = torch.tensor([[k < len(ends) for k in range(n_options)] for _, _, _, ends in encoded], device=device)
        rows = torch.arange(len(samples), device=device).unsqueeze(1)
        picked = logits[rows, where]  # [batch, options, vocab]
        z = picked[..., self.yes] - picked[..., self.no]
        return z.masked_fill(~valid, float("-inf"))

    @staticmethod
    def yes_no_device(model):
        return next(model.parameters()).device

    def probabilities(self, model, samples):
        """pi_k = p_k / sum_j p_j with p_k = sigmoid(z_k), computed in log space."""
        log_p = F.logsigmoid(self.option_logits(model, samples))
        return (log_p - log_p.logsumexp(-1, keepdim=True)).exp()

    def loss(self, model, samples):
        """Binary cross entropy of every question against 'is this the correct option'; mean over a sample's questions."""
        z = self.option_logits(model, samples)
        valid = torch.isfinite(z)
        target = torch.zeros_like(z)
        target[torch.arange(len(samples)), torch.tensor([s["answer"] for s in samples])] = 1.0
        with torch.autocast(device_type=z.device.type, enabled=False):
            bce = F.binary_cross_entropy_with_logits(z.masked_fill(~valid, 0.0), target, reduction="none")
        return ((bce * valid).sum(-1) / valid.sum(-1)).mean()
