"""Part 2, steps 4-5 on a CPU: calibration maths, and the readout checks on a tiny random Qwen3.

The tiny-model tests need the Qwen3 tokenizer in the local HF cache and the built data; the same check functions
run on the real model and the trained weights in part2.evaluation.checks.
"""

import math

import numpy as np
import pytest
import torch

from part2.evaluation.calibration import ece, fit_temperature, log_probabilities, nll, reliability_bins
from part2.evaluation.collect import reversed_sample
from part2.evaluation.extras import flips, position_bias, risk_coverage, teacher_agreement
from part2.evaluation.report import ScoredSet


# ---- calibration (no model)

def test_softmax_and_temperature():
    z = np.array([[2.0, 0.0, -np.inf]])
    p = np.exp(log_probabilities(z, "softmax", 2.0))[0]
    assert np.allclose(p[:2], np.exp([1.0, 0.0]) / np.exp([1.0, 0.0]).sum()) and p[2] == 0


def test_r3_choice_is_sigmoid_renormalised_and_noul_is_not():
    z = np.array([[2.0, -1.0, 0.5]])
    s = 1 / (1 + np.exp(-z[0] / 2))
    assert np.allclose(np.exp(log_probabilities(z, "yes_no", 2.0))[0], s / s.sum())
    noul = np.array([[1.5, 7.0], [7.0, -0.3]])  # the "yes" question is column 0 in the first row, 1 in the second
    p = np.exp(log_probabilities(noul, "yes_no", 1.0, noul_yes_index=np.array([0, 1])))
    sig = lambda x: 1 / (1 + math.exp(-x))
    assert np.allclose(p, [[sig(1.5), 1 - sig(1.5)], [sig(0.3), sig(-0.3)]])  # z_no is not used


def test_fit_temperature_recovers_the_generating_temperature():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(20000, 5)) * 2
    p = np.exp(log_probabilities(true_logits, "softmax"))
    answers = np.array([rng.choice(5, p=row) for row in p])
    t = fit_temperature(true_logits * 3, answers, "softmax")  # overconfident by 3
    assert abs(t - 3) < 0.15
    assert nll(true_logits * 3, answers, "softmax", t) < nll(true_logits * 3, answers, "softmax")


def test_fit_temperature_for_r3():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5000, 4)) * 2
    p = np.exp(log_probabilities(z, "yes_no"))
    answers = np.array([rng.choice(4, p=row) for row in p])
    assert abs(fit_temperature(z / 2, answers, "yes_no") - 0.5) < 0.05


def test_ece_and_bins():
    confidence = np.array([0.95, 0.95, 0.55, 0.55])
    correct = np.array([True, False, True, True])
    count, mean_confidence, accuracy = reliability_bins(confidence, correct, 15)
    assert count.sum() == 4 and count[14] == 2 and count[8] == 2
    assert math.isclose(ece(confidence, correct), 0.5 * abs(0.5 - 0.95) + 0.5 * abs(1.0 - 0.55))
    assert ece(np.array([1.0, 1.0]), np.array([True, True])) == 0.0  # confidence 1 goes to the last bin


def test_reversed_sample_follows_the_answer():
    s = {"id": "x", "split": "test", "options": [{"name": n, "description": None} for n in "abcd"], "answer": 1,
         "meta": {}}
    r = reversed_sample(s)
    assert [o["name"] for o in r["options"]] == list("dcba") and r["options"][r["answer"]]["name"] == "b"
    assert r["id"] == "x~r0"


# ---- the checks of step 4 on a tiny random Qwen3

try:
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

    from part2.data import Banking77, MixedTrain, TypedDecisions

    TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    SAMPLES = Banking77().load("test_unseen")[:3] + TypedDecisions().load("test")[:3]
    TRAIN = MixedTrain().load("train")
except Exception:  # no cache or no data
    TOKENIZER = None

needs_model = pytest.mark.skipif(TOKENIZER is None, reason="needs the Qwen3 tokenizer and the built data")


def tiny(kind, dtype=torch.float32):
    from part2.training import R1MarkerReadout, R2CausalReadout, R3YesNoReadout, add_lora
    config = Qwen3Config(vocab_size=len(TOKENIZER), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    torch.manual_seed(0)
    backbone = (Qwen3ForCausalLM if kind == "r3_yes_no" else Qwen3Model)(config).to(dtype)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    readout = {"r1_marker": lambda: R1MarkerReadout(TOKENIZER, 32), "r2_causal": lambda: R2CausalReadout(TOKENIZER, 32),
               "r3_yes_no": lambda: R3YesNoReadout(TOKENIZER)}[kind]()
    return add_lora(backbone, seed=0), readout


@needs_model
def test_r3_packed_equals_separate_calls_in_fp32():
    from part2.evaluation.checks import r3_packed_vs_separate
    model, readout = tiny("r3_yes_no")
    result = r3_packed_vs_separate(model.eval(), readout, SAMPLES)
    assert result["passed"] and result["max_abs_diff_log_pi"] < 1e-4


@needs_model
def test_r3_is_order_invariant():
    from part2.evaluation.checks import r3_reversal
    model, readout = tiny("r3_yes_no")
    result = r3_reversal(model.eval(), readout, SAMPLES, batch_size=3)
    assert result["max_abs_diff_log_pi"] < 1e-4 and result["answers_changed"] == 0


@needs_model
def test_a_broken_mask_is_caught():
    """Without the block mask every question sees the earlier ones: the packed scores leave the separate ones."""
    from part2.evaluation.checks import r3_packed_vs_separate
    from part2.training.r3_yes_no import R3YesNoReadout
    model, readout = tiny("r3_yes_no")
    original = R3YesNoReadout.attention_mask
    try:
        R3YesNoReadout.attention_mask = staticmethod(
            lambda segments, dtype: original((segments >= 0).long() - (segments < 0).long(), dtype))
        assert not r3_packed_vs_separate(model.eval(), readout, SAMPLES)["passed"]
    finally:
        R3YesNoReadout.attention_mask = staticmethod(original)


@needs_model
def test_no_heldout_intent_is_a_training_option():
    from part2.evaluation.checks import heldout_names
    assert heldout_names(TRAIN)["passed"]
    poisoned = TRAIN[:2] + [{**TRAIN[0], "options": [{"name": "exchange rate", "description": None}]}]
    assert heldout_names(poisoned)["heldout_names_in_training_options"] == ["exchange rate"]


@needs_model
@pytest.mark.parametrize("kind", ["r1_marker", "r2_causal", "r3_yes_no"])
def test_gradients_reach_every_trainable_weight(kind):
    from part2.evaluation.checks import gradients
    from part2.training import TrainConfig
    model, readout = tiny(kind)
    batches = [TRAIN[i:i + 2] for i in range(0, 6, 2)]
    result = gradients(model, readout, batches, TrainConfig(micro_batch_size=2))
    assert result["unskipped_steps"][0] == 0 and result["passed"]
    assert result["n_params"]["lora_A"] == result["n_params"]["lora_B"] == 2 * 7  # 2 layers x 7 projections


# ---- extras (no model)

def scored(logits, answers, names=None, ids=None, types=None, kind="softmax"):
    n = len(answers)
    return ScoredSet({"logits": torch.tensor(logits, dtype=torch.float32), "answers": answers,
                      "types": types or ["choice"] * n, "names": names or [["a", "b", "c"]] * n,
                      "ids": ids or [f"q{i}" for i in range(n)], "prefill": [1] * n}, kind)


def test_risk_coverage_answers_the_most_confident_first():
    curve = risk_coverage(np.array([0.6, 0.9, 0.7, 0.8]), np.array([0.0, 1.0, 0.0, 1.0]),
                          coverages=np.array([0.25, 0.5, 0.75, 1.0]))
    assert np.allclose(curve, [1.0, 1.0, 2 / 3, 0.5])


def test_position_bias_of_a_readout_that_always_picks_the_last_option():
    s = scored([[0.0, 0.0, 5.0]] * 3, [0, 1, 2])
    bias = position_bias({"banking77_test_seen": s, "banking77_test_unseen": s})
    assert bias["answer_share"] == [0.0, 0.0, 1.0] and bias["accuracy_by_gold_position"] == [0.0, 0.0, 1.0]


def test_teacher_agreement_is_zero_for_the_teacher_itself():
    teacher = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    s = scored(np.log(teacher).tolist(), [0, 2], types=["choice", "choice"])
    out = teacher_agreement(s, {"choice": 1.0, "noul": 1.0}, {f"q{i}": t for i, t in enumerate(teacher)})["choice"]
    assert out["before"]["kl"] == pytest.approx(0, abs=1e-6) and out["before"]["brier"] == pytest.approx(0, abs=1e-9)
    assert out["uniform"]["kl"] > 0.2


def test_flips_compare_option_names_not_positions():
    original = scored([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], [0, 1], names=[["x", "y", "z"]] * 2)
    reordered = scored([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]], [2, 1], names=[["z", "y", "x"]] * 2,
                       ids=["q0~r0", "q1~r0"])
    assert flips(original, reordered, "~r0").tolist() == [False, True]  # x stays x; y becomes x
    with pytest.raises(AssertionError):
        flips(original, reordered, "~r2")
