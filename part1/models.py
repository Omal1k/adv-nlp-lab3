"""Loading both models and generating answers with greedy decoding."""

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# Both models share the Qwen2.5 vocabulary.
IM_END_ID = 151645      # <|im_end|>: end of the assistant turn
ENDOFTEXT_ID = 151643   # <|endoftext|>: end of text, also the pad token
END_TOKEN_IDS = [IM_END_ID, ENDOFTEXT_ID]


def load_model(name, device, dtype, trust_remote_code=False):
    """Load a model in eval mode. dtype is a string such as "float16"."""
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=getattr(torch, dtype),
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def make_answer(new_token_ids, tokenizer, max_new_tokens):
    """Cut generated tokens at max_new_tokens and at the first end token.

    The same function is used for both models, so the answer length and the
    "cut at 512 tokens" flag mean the same thing for both.
    """
    token_ids = new_token_ids[:max_new_tokens]
    finished = False
    for position, token_id in enumerate(token_ids):
        if token_id in END_TOKEN_IDS:
            token_ids = token_ids[:position]
            finished = True
            break

    return {
        "response": tokenizer.decode(token_ids, skip_special_tokens=True),
        "n_tokens": len(token_ids),
        "finished": finished,  # False means the answer was cut at max_new_tokens
    }


# ---------- autoregressive parent ----------

def set_greedy_generation_config(model, max_new_tokens):
    """Replace the model's default generation settings with plain greedy decoding.

    Qwen2.5-Instruct ships generation_config.json with sampling and
    repetition_penalty=1.1. A repetition penalty changes the argmax, so it is
    not greedy decoding. We replace the whole config instead of passing one to
    generate(), because transformers fills fields that are left at their
    defaults in a passed config from the model's config.
    """
    model.generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=END_TOKEN_IDS,
        pad_token_id=ENDOFTEXT_ID,
    )


@torch.no_grad()
def generate_parent(model, tokenizer, prompts, max_new_tokens, batch_size):
    """Greedy decoding with the key-value cache, in batches with left padding.

    Returns (answers, n_calls). Every generated column of a batch is one
    batched forward call (the prefill gives the first token), so n_calls is
    the sum of the generated lengths of the batches. Every answer also gets
    "passes": the passes while the row was unfinished (the pass that produces
    <|im_end|> included).
    """
    set_greedy_generation_config(model, max_new_tokens)
    tokenizer.padding_side = "left"  # so that every row ends at the last prompt token

    answers = []
    n_calls = 0
    for start in tqdm(range(0, len(prompts), batch_size), desc="parent"):
        batch_prompts = prompts[start:start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        output_ids = model.generate(**inputs, use_cache=True)

        prompt_length = inputs["input_ids"].shape[1]
        n_calls += output_ids.shape[1] - prompt_length
        for row in output_ids[:, prompt_length:].tolist():
            answer = make_answer(row, tokenizer, max_new_tokens)
            if answer["finished"]:
                answer["passes"] = answer["n_tokens"] + 1
            else:
                answer["passes"] = answer["n_tokens"]
            answers.append(answer)
    return answers, n_calls


# ---------- diffusion model ----------

@torch.no_grad()
def generate_diffusion(model, tokenizer, prompt, max_new_tokens, threshold, block_size, small_block_size):
    """One prompt with the model's own sampler (it handles one prompt at a time).

    temperature=0 means greedy: every committed position takes its argmax.
    threshold=1.0 commits one token per step, threshold<1 the reference rule.
    """
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    output_ids = model.generate(
        inputs["input_ids"],
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        threshold=threshold,
        block_size=block_size,
        small_block_size=small_block_size,
        use_block_cache=False,
        temperature=0,
    )
    prompt_length = inputs["input_ids"].shape[1]
    new_ids = output_ids[0, prompt_length:].tolist()
    return make_answer(new_ids, tokenizer, max_new_tokens)
