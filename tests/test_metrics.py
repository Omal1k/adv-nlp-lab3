import math
from functools import partial

import torch

from part2.data.base import reorder_sample
from part2.training.metrics import chance_mrr, compute_metrics, flatten, mrr, pad_stack

close = partial(math.isclose, rel_tol=1e-6)  # the metrics are float32
NEG = float("-inf")


def sample(sid, n, answer):
    names = ["yes", "no"] if n == 2 else [f"o{i}" for i in range(n)]
    return {"id": sid, "source": "x", "split": "val", "context": "", "question": "",
            "options": [{"name": name, "description": None} for name in names], "answer": answer, "meta": {}}


def test_mrr_and_rank():
    logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0], [1.0, 3.0, 2.0]])
    assert close(mrr(logits, torch.tensor([0, 0, 0])), (1 + 1 / 3 + 1 / 3) / 3)
    assert mrr(torch.tensor([[1.0, NEG, NEG]]), torch.tensor([0])) == 1.0  # missing options never outrank


def test_chance_mrr():
    assert close(chance_mrr(8), sum(1 / k for k in range(1, 9)) / 8)
    assert close(chance_mrr(2), 0.75)


def test_accuracy_mrr_groups_and_yes_no_has_no_mrr():
    samples = [sample("a", 4, 0), sample("b", 4, 1), sample("c", 2, 0)]
    logits = pad_stack([torch.tensor([[2.0, 1.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0]]), torch.tensor([[0.0, 1.0]])])
    r = compute_metrics(samples, logits)
    assert close(r["all"]["accuracy"], 1 / 3) and "mrr" not in r["all"]
    assert r["choice"]["accuracy"] == 0.5 and close(r["choice"]["mrr"], 0.75)
    assert r["yes_no"]["accuracy"] == 0.0 and "mrr" not in r["yes_no"]
    assert close(r["choice"]["chance_mrr"], chance_mrr(4))


def test_flip_rate():
    a, b = sample("a", 4, 0), sample("b", 4, 0)
    reordered = [reorder_sample(a, [3, 2, 1, 0], 1), reorder_sample(a, [1, 0, 3, 2], 2),
                 reorder_sample(b, [3, 2, 1, 0], 1), reorder_sample(b, [1, 0, 3, 2], 2)]
    logits = torch.tensor([[9.0, 0, 0, 0], [9.0, 0, 0, 0]])  # both predict o0
    # a: variant 1 follows o0 (now at position 3), variant 2 flips to o1 (position 0); b: follows o0 in both
    reordered_logits = torch.tensor([[0.0, 0, 0, 9], [9.0, 0, 0, 0], [0.0, 0, 0, 9], [0.0, 9, 0, 0]])
    r = compute_metrics([a, b], logits, reordered, reordered_logits)["all"]
    assert r["flip_rate"] == 0.5
    assert close(r["disagreement"], (2 / 3 + 0) / 2)  # a: pairs (o0,o0) (o0,o1) (o0,o1)
    assert r["accuracy"] == 1.0
    assert r["accuracy_reordered"] == 0.75  # a's variant 2 predicts o1
    assert close(r["chance_flip_rate"], 1 - 0.25 ** 2)


def test_flatten():
    flat = flatten({"all": {"accuracy": 1.0}, "choice": {"mrr": 0.5}}, "val/")
    assert flat == {"val/accuracy": 1.0, "val/choice/mrr": 0.5}
