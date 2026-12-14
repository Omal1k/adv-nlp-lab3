"""Trainer on a tiny random Qwen2 (CPU). Needs the Qwen tokenizer in the local HF cache and the built data."""

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, Qwen2Model

from part2.data import Banking77, TypedDecisions
from part2.training import R0LettersReadout, R1MarkerReadout, R2CausalReadout, R3YesNoReadout, TrainConfig, Trainer, add_lora

try:
    TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    TRAIN = Banking77().load("val")[:6] + TypedDecisions().load("val")[:6]
    EVAL = {"banking77": (Banking77().load("val")[:4], Banking77().load("val_reordered")[:8])}
except Exception:  # no cache or no data
    pytest.skip("needs the Qwen tokenizer and the built data", allow_module_level=True)


class Recorder:
    def __init__(self):
        self.train, self.evals, self.models = [], [], []

    def log_train(self, step, **values):
        self.train.append((step, values))

    def log_eval(self, prefix, step, results):
        self.evals.append((prefix, step, results))

    def log_model(self, path, metadata=None):
        self.models.append(path)


def tiny(kind, dtype=torch.float32):
    config = Qwen2Config(vocab_size=len(TOKENIZER), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    backbone = (Qwen2ForCausalLM if kind in ("r0_letters", "r3_yes_no") else Qwen2Model)(config).to(dtype)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    readout = {"r0_letters": lambda: R0LettersReadout(TOKENIZER),
               "r1_marker": lambda: R1MarkerReadout(TOKENIZER, hidden_size=32),
               "r2_causal": lambda: R2CausalReadout(TOKENIZER, hidden_size=32),
               "r3_yes_no": lambda: R3YesNoReadout(TOKENIZER)}[kind]()
    return add_lora(backbone, seed=0), readout


def test_lora_targets_and_random_init():
    model, _ = tiny("r1_marker")
    names = {n.split(".")[-4] for n, _ in model.named_parameters() if "lora_A" in n}
    assert names == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert all(p.abs().sum() > 0 for n, p in model.named_parameters() if "lora_B" in n)  # not zero at the start
    assert {p.shape[0] for n, p in model.named_parameters() if "lora_A" in n} == {16}


@pytest.mark.parametrize("kind", ["r0_letters", "r1_marker", "r2_causal", "r3_yes_no"])
def test_fp16_backbone_fp32_lora_and_head_get_gradients(kind):
    model, readout = tiny(kind, torch.float16)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.float32 for p in trainable)
    assert all(p.dtype == torch.float16 for n, p in model.named_parameters() if not p.requires_grad)
    assert all(p.dtype == torch.float32 for p in readout.parameters())
    model.train()
    loss = readout.loss(model, TRAIN[:4])
    assert loss.dtype == torch.float32
    loss.backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in trainable)  # through checkpointing
    assert sum(p.grad.abs().sum() for p in trainable) > 0
    for p in readout.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["r0_letters", "r1_marker", "r2_causal", "r3_yes_no"])
def test_one_epoch(kind, tmp_path):
    model, readout = tiny(kind)
    lora_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    base_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    head_before = [p.detach().clone() for p in readout.parameters()]

    logger = Recorder()
    config = TrainConfig(micro_batch_size=2, grad_accum_steps=2, log_every=1, eval_every=2, eval_subset=2, eval_batch_size=2)
    final = Trainer(model, readout, config, logger, out_dir=tmp_path).train(TRAIN, EVAL, EVAL)

    assert [step for step, _ in logger.train] == [1, 2, 3]  # 12 samples / (2 x 2)
    assert all(v["loss"] > 0 and v["samples"] > 0 for _, v in logger.train) and logger.train[-1][1]["samples"] == 12
    assert [(p, s) for p, s, _ in logger.evals] == [
        ("val/banking77", 0), ("val/banking77", 2), ("val/banking77", 3), ("test/banking77", 3)]
    assert set(final) == {"val", "test"} and "flip_rate" in final["val"]["banking77"]["all"]
    assert any(not torch.equal(p, lora_before[n]) for n, p in model.named_parameters() if n in lora_before)
    assert all(torch.equal(p, base_before[n]) for n, p in model.named_parameters() if n in base_before)
    assert all(not torch.equal(a, b) for a, b in zip(readout.parameters(), head_before))
    assert logger.models == [tmp_path]  # the weights went to the logger once, after being saved
    assert (tmp_path / "lora" / "adapter_config.json").exists() and (tmp_path / "readout.pt").exists()


def test_r2_is_causal_and_the_query_sees_everything():
    model, readout = tiny("r2_causal")
    model.eval()
    sample = Banking77().load("val")[0]
    changed = {**sample, "options": [sample["options"][0]] + sample["options"][1:][::-1]}
    with torch.no_grad():
        h_q, h_k, _ = readout.hidden_states(model, [sample])
        h_q2, h_k2, _ = readout.hidden_states(model, [changed])
    assert torch.allclose(h_k[0, 0], h_k2[0, 0], atol=1e-6)      # option 0 does not see the options after it
    assert not torch.allclose(h_q, h_q2, atol=1e-6)               # the last token sees all of them
    ids, ends = readout.encode(sample)
    assert ids[-1] == readout.query_token and all(ids[e] == readout.box_end for e in ends)


def test_r3_mask_and_positions():
    readout = R3YesNoReadout(TOKENIZER)
    ids, segments, positions, ends = readout.encode(Banking77().load("val")[0])
    n_query = segments.index(1)
    assert segments[:n_query] == [0] * n_query and sorted(set(segments)) == list(range(9)) and len(ends) == 8
    assert all(positions[segments.index(k)] == n_query for k in range(1, 9))  # every question restarts after the query
    assert positions[:n_query] == list(range(n_query))

    mask = R3YesNoReadout.attention_mask(torch.tensor([[0, 0, 1, 1, 2, 2, -1]]), torch.float32)[0, 0] == 0  # True = sees
    expected = torch.tensor([[1, 0, 0, 0, 0, 0, 0],   # query: itself only, causally
                             [1, 1, 0, 0, 0, 0, 0],
                             [1, 1, 1, 0, 0, 0, 0],   # question 1: query and itself
                             [1, 1, 1, 1, 0, 0, 0],
                             [1, 1, 0, 0, 1, 0, 0],   # question 2: query and itself, not question 1
                             [1, 1, 0, 0, 1, 1, 0],
                             [0, 0, 0, 0, 0, 0, 1]], dtype=torch.bool)  # padding: itself
    assert torch.equal(mask, expected)


def test_r3_probabilities_and_bce():
    readout = R3YesNoReadout(TOKENIZER)
    z = torch.tensor([[2.0, -1.0, float("-inf")], [0.0, 0.0, 0.0]])
    readout.option_logits = lambda model, samples: z
    samples = [{"answer": 0}, {"answer": 2}]
    p = torch.sigmoid(torch.tensor([2.0, -1.0]))
    assert torch.allclose(readout.probabilities(None, samples)[0], torch.cat([p / p.sum(), torch.zeros(1)]))
    assert torch.allclose(readout.probabilities(None, samples).sum(-1), torch.ones(2))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    first = bce(torch.tensor([2.0, -1.0]), torch.tensor([1.0, 0.0]))                  # the missing option is not a question
    second = bce(torch.tensor([0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(readout.loss(None, samples), (first + second) / 2)


@pytest.mark.parametrize("kind", ["r1_marker", "r3_yes_no"])
def test_saved_weights_load_back_and_analysis_hooks(kind, tmp_path):
    from part2.analysis.attention import attention_mass, attention_of, layout_of
    from part2.analysis.loading import load_weights
    from part2.analysis.rope import gap_sweep, query_length

    model, readout = tiny(kind)
    Trainer(model, readout, TrainConfig(micro_batch_size=2, grad_accum_steps=1, eval_every=0, eval_at_start=False, eval_batch_size=2),
            Recorder(), out_dir=tmp_path).train(TRAIN[:4], EVAL)  # a few steps, so the weights differ from the init
    fresh, fresh_readout = tiny(kind)
    fresh.eval(), fresh_readout.eval(), model.eval(), readout.eval()
    samples = TRAIN[:3]
    with torch.no_grad():
        before = fresh_readout.option_logits(fresh, samples)
        load_weights(fresh, fresh_readout, tmp_path)
        after = fresh_readout.option_logits(fresh, samples)
        expected = readout.option_logits(model, samples)
    assert not torch.allclose(before, expected) and torch.allclose(after, expected, atol=1e-5)

    sweep = gap_sweep(model, readout, samples, [0, 50], batch_size=2)
    assert sweep[0]["changed"].sum() == 0 and set(sweep) == {0, 50}  # gap 0 is the normal run
    assert query_length(readout, samples[0]) == layout_of(readout, samples[0]).segment.index(1)
