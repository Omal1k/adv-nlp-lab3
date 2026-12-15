"""Options listed as A, B, C, ...; the model answers with a letter, or with yes / no for noul questions.

Nothing is generated: one forward pass of a causal LM, and the logits of the candidate tokens (one per option)
at the position after the prompt are the option logits.
"""

from string import ascii_uppercase

import torch

from part2.data.base import render_option
from part2.training.base import Readout, is_yes_no


class R0LettersReadout(Readout):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.tokenizer.padding_side = "left"  # the last position is then the one that predicts the answer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def build_prompt(self, sample):
        if is_yes_no(sample):
            options = "\n".join(render_option(o) for o in sample["options"])
            ending = "Answer with yes or no."
        else:
            options = "\n".join(f"{letter}. {render_option(o)}" for letter, o in zip(ascii_uppercase, sample["options"]))
            # "only ..., nothing else": with "Answer with the letter of the correct option." Qwen3-0.6B starts with
            # "The" / "Answer" and puts ~6% of its mass on the letters (40 BANKING77 test items: accuracy 0.35);
            # with this ending the mass on the letters is 0.98 and the accuracy 0.70.
            ending = "Answer with only the letter of the correct option, nothing else."
        return self.apply_chat_template(
            f"{sample['context']}\n\n{sample['question']}\n\n{options}\n\n{ending}")

    def answer_labels(self, sample):
        if is_yes_no(sample):
            return [o["name"] for o in sample["options"]]
        return list(ascii_uppercase[:len(sample["options"])])

    def apply_chat_template(self, user_message):
        """The user message as a chat turn when the tokenizer has a template, so the answer starts right after it.

        enable_thinking=False is for Qwen3: its template then ends with an empty <think></think> block, so the next
        token is the answer and not the start of a reasoning. Templates without that switch ignore it.
        """
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_message}], tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        return user_message + "\n"

    def candidate_ids(self, sample):
        """Token id of each option: the first token of its answer label."""
        ids = [self.tokenizer.encode(label, add_special_tokens=False)[0] for label in self.answer_labels(sample)]
        assert len(set(ids)) == len(ids), f"answer labels share a first token: {self.answer_labels(sample)}"
        return ids

    def prefill_length(self, sample):
        """Tokens of the one sequence the model reads for this decision."""
        return len(self.tokenizer.encode(self.build_prompt(sample), add_special_tokens=False))

    def option_logits_and_mass(self, model, samples):
        """(option logits, probability mass of the full next-token softmax that falls on the K candidate tokens).

        The softmax over the K candidates hides how much of the model's mass goes elsewhere; the mass shows it.
        """
        prompts = [self.build_prompt(s) for s in samples]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        position_ids = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # padding is on the left
        last = model(**batch, position_ids=position_ids, logits_to_keep=1).logits[:, -1, :]  # lm head at the last position only

        candidates = [self.candidate_ids(s) for s in samples]
        width = max(len(c) for c in candidates)
        ids = torch.tensor([c + [c[0]] * (width - len(c)) for c in candidates], device=last.device)
        valid = torch.tensor([[i < len(c) for i in range(width)] for c in candidates], device=last.device)
        logits = last.gather(1, ids).float().masked_fill(~valid, float("-inf"))
        mass = (logits.logsumexp(-1) - last.float().logsumexp(-1)).exp()
        return logits, mass

    def option_logits(self, model, samples):
        return self.option_logits_and_mass(model, samples)[0]
