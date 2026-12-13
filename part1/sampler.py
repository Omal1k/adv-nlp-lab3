"""Batched block-diffusion sampler for Fast-dLLM v2 with four unmasking rules.

This is the model's own generate() (with use_block_cache=False and
temperature=0) rewritten for a batch:

- Whole 32-token blocks of the prompt are encoded once into the key-value
  cache (the prefill). The rest of the prompt starts the first block; if the
  prompt ends exactly at a block boundary, the first block starts with the
  token the prefill predicts.
- A block is filled sub-block by sub-block (8 positions). In every step the
  whole block (the "window", always 32 tokens) is run through the model with
  the cache, the logits are shifted by one position, and the rule decides
  which masked positions of the current sub-block get their argmax token.
- When a block has no masks left, it is run once more to add it to the cache;
  the last logit of that pass gives the first token of the next block.
- A row stops when its answer contains <|im_end|> with no mask before it.

Batching. Prompts have different lengths, so each row is padded on the LEFT
with whole 32-token blocks until all rows have the same number of cached
columns. Block boundaries then coincide in all rows, and the batch moves
through the blocks together. A row that finished its sub-block (or stopped)
waits; the rule is applied to every row separately. The pad columns are hidden
by our own attention mask, and every row gets its own position ids.
"""

import torch
from transformers import DynamicCache

MASK_ID = 151665     # |<MASK>|
IM_END_ID = 151645   # <|im_end|>
PAD_ID = 151643      # <|endoftext|>

RULES = ["threshold", "low_confidence", "margin", "random"]


# ---------- the four rules ----------

def select_positions(rule, confidence, margin, masked, k, threshold, random_scores):
    """Choose which positions of the sub-block to commit. All tensors are [batch, sub_block].

    confidence     top-1 probability of every position
    margin         top-1 minus top-2 probability (only needed for "margin")
    masked         True where the position is masked AND the row takes a step
    random_scores  uniform numbers from the row's own generator (only for "random")

    threshold       every position with confidence > threshold, and always the most confident one
    low_confidence  the k positions with the largest confidence
    margin          the k positions with the largest margin
    random          k positions chosen uniformly at random
    """
    if rule == "threshold":
        # the same operations as the reference sampler
        scores = confidence.masked_fill(~masked, -torch.inf)
        commit = scores > threshold
        most_confident = scores.argmax(dim=-1)
        commit[torch.arange(len(commit)), most_confident] = True
        return commit & masked

    if rule == "low_confidence":
        scores = confidence
    elif rule == "margin":
        scores = margin
    elif rule == "random":
        scores = random_scores
    else:
        raise ValueError(f"unknown rule {rule}")

    # a stable sort keeps the first position among equal scores, like argmax does,
    # so low_confidence with k=1 commits the same position as threshold with tau=1
    scores = scores.masked_fill(~masked, -torch.inf)
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    commit = torch.zeros_like(masked)
    commit.scatter_(1, order[:, :k], True)
    return commit & masked


def draw_random_scores(generators, needs_step, size):
    """One uniform number per position, drawn only for rows that take a step.

    Every problem has its own generator, so the numbers a problem gets do not
    depend on the other problems in the batch.
    """
    scores = torch.zeros(len(generators), size)
    for row, takes_step in enumerate(needs_step.tolist()):
        if takes_step:
            scores[row] = torch.rand(size, generator=generators[row])
    return scores.to(needs_step.device)


# ---------- attention masks and the forward pass ----------

def prefill_mask(pad_lengths, length, block_size):
    """[batch, 1, query, key] mask for the prefill: block-causal, pad columns hidden.

    A pad query may see itself, so that no row of the mask is empty
    (an empty row gives NaN, which would leak into the cache).
    """
    columns = torch.arange(length, device=pad_lengths.device)
    block_causal = (columns[:, None] // block_size) >= (columns[None, :] // block_size)
    not_pad = columns[None, :] >= pad_lengths[:, None]
    diagonal = torch.eye(length, dtype=torch.bool, device=pad_lengths.device)
    mask = (block_causal[None, :, :] & not_pad[:, None, :]) | diagonal[None, :, :]
    return mask[:, None, :, :]


def window_mask(pad_lengths, cache_length, window_size):
    """[batch, 1, query, key] mask for a window step: everything except the pad columns."""
    columns = torch.arange(cache_length + window_size, device=pad_lengths.device)
    not_pad = columns[None, :] >= pad_lengths[:, None]
    return not_pad[:, None, None, :].expand(-1, 1, window_size, -1)


def forward(model, input_ids, position_ids, attention_mask, cache, update_cache):
    """One forward pass of Fast-dLLM v2 with our own attention mask.

    In eval mode the model ignores its attention_mask argument and builds a
    block-causal mask with Fast_dLLM_QwenModel.eval_mask. For this call we
    replace that method with one that returns our mask.
    """
    model.model.eval_mask = lambda seqlen, block_size, cache_seq_len: attention_mask
    try:
        output = model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            update_past_key_values=update_cache,
        )
    finally:
        del model.model.eval_mask
    return output.logits


def next_token_trace(logits, rows, block_index):
    """Trace entries for the token predicted after a block (or after the prefill)."""
    probs = torch.softmax(logits[:, -1, :], dim=-1)
    top2 = torch.topk(probs, 2, dim=-1).values
    entries = {}
    for row in rows:
        entries[row] = {
            "kind": "next_token",
            "block": block_index,
            "token": probs[row].argmax().item(),
            "margin": (top2[row, 0] - top2[row, 1]).float().item(),
        }
    return entries


def find_stopped_rows(window, answer_start):
    """True for rows whose answer part of the window has <|im_end|> with no mask before it."""
    columns = torch.arange(window.shape[1], device=window.device)
    in_answer = columns[None, :] >= answer_start[:, None]
    is_stop = (window == IM_END_ID) & in_answer
    has_stop = is_stop.any(dim=1)
    first_stop = torch.where(has_stop, is_stop.int().argmax(dim=1), window.shape[1])
    mask_before_stop = ((window == MASK_ID) & (columns[None, :] < first_stop[:, None])).any(dim=1)
    return has_stop & ~mask_before_stop


# ---------- the sampler ----------

@torch.no_grad()
def generate_batch(
    model,
    prompt_ids,
    rule,
    max_new_tokens,
    threshold=0.9,
    k=1,
    seeds=None,
    block_size=32,
    small_block_size=8,
    trace=False,
):
    """Generate answers for a batch of tokenized prompts.

    prompt_ids  list of token id lists, one per problem
    seeds       one seed per problem, used by the "random" rule
    trace       also return, for every step a row takes, the confidences,
                margins and commits of its sub-block (for the tests)

    Returns (rows, n_calls). Every row has "token_ids" (the answer tokens, at
    least max_new_tokens unless the row stopped; cut them with make_answer) and
    "passes" (forward passes while the row was unfinished, prefill included).
    n_calls is the number of batched forward calls.
    """
    device = model.device
    batch_size = len(prompt_ids)
    for ids in prompt_ids:
        assert len(ids) > block_size, "prompts of one block or less are not supported"

    # whole prompt blocks go to the cache, the rest of the prompt starts the first window
    full_blocks = [len(ids) // block_size for ids in prompt_ids]
    cache_length = max(full_blocks) * block_size
    pad_lengths = [cache_length - n * block_size for n in full_blocks]  # multiples of block_size

    prefix = torch.full((batch_size, cache_length), PAD_ID, dtype=torch.long)
    window = torch.full((batch_size, block_size), MASK_ID, dtype=torch.long)
    answer_start = []  # first window position that belongs to the answer
    for row, ids in enumerate(prompt_ids):
        n_cached = full_blocks[row] * block_size
        prefix[row, pad_lengths[row]:] = torch.tensor(ids[:n_cached])
        tail = ids[n_cached:]
        window[row, :len(tail)] = torch.tensor(tail, dtype=torch.long)
        answer_start.append(len(tail))

    prefix = prefix.to(device)
    window = window.to(device)
    pad_lengths = torch.tensor(pad_lengths, device=device)
    answer_start = torch.tensor(answer_start, device=device)

    generators = None
    if rule == "random":
        generators = [torch.Generator().manual_seed(seed) for seed in seeds]

    answers = [[] for _ in range(batch_size)]
    traces = [[] for _ in range(batch_size)]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    passes = torch.zeros(batch_size, dtype=torch.long, device=device)

    # prefill
    cache = DynamicCache()
    columns = torch.arange(cache_length, device=device)
    prefix_positions = (columns[None, :] - pad_lengths[:, None]).clamp(min=0)
    logits = forward(model, prefix, prefix_positions, prefill_mask(pad_lengths, cache_length, block_size), cache, True)
    n_calls = 1
    passes += 1

    # a prompt that ends at a block boundary: the first answer token comes from the prefill
    next_tokens = logits[:, -1, :].argmax(dim=-1)
    window[:, 0] = torch.where(answer_start == 0, next_tokens, window[:, 0])
    if trace:
        rows_from_prefill = (answer_start == 0).nonzero().flatten().tolist()
        for row, entry in next_token_trace(logits, rows_from_prefill, -1).items():
            traces[row].append(entry)

    block_index = 0
    while True:
        positions = cache_length - pad_lengths[:, None] + torch.arange(block_size, device=device)[None, :]
        mask = window_mask(pad_lengths, cache_length, block_size)

        for sub_start in range(0, block_size, small_block_size):
            sub_end = sub_start + small_block_size
            while True:
                stopped = find_stopped_rows(window, answer_start)
                active = ~finished & ~stopped
                sub_block_masked = window[:, sub_start:sub_end] == MASK_ID
                needs_step = active & sub_block_masked.any(dim=1)
                if not needs_step.any():
                    break

                logits = forward(model, window, positions, mask, cache, False)
                n_calls += 1
                passes += active.long()

                # the logit of position i comes from position i-1 (token shift)
                shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)[:, sub_start:sub_end]
                probs = torch.softmax(shifted, dim=-1)
                tokens = probs.argmax(dim=-1)
                confidence = torch.gather(probs, -1, tokens[..., None]).squeeze(-1)

                margin = None
                if rule == "margin" or trace:
                    top2 = torch.topk(probs, 2, dim=-1).values
                    margin = top2[..., 0] - top2[..., 1]

                random_scores = None
                if rule == "random":
                    random_scores = draw_random_scores(generators, needs_step, small_block_size)

                masked = sub_block_masked & needs_step[:, None]
                commit = select_positions(rule, confidence, margin, masked, k, threshold, random_scores)

                sub_block = window[:, sub_start:sub_end]  # a view: writing into it changes the window
                sub_block[commit] = tokens[commit]

                if trace:
                    for row in needs_step.nonzero().flatten().tolist():
                        traces[row].append({
                            "kind": "sub_block",
                            "block": block_index,
                            "sub_block": sub_start // small_block_size,
                            "masked": masked[row].tolist(),
                            "confidence": confidence[row].float().tolist(),
                            "margin": margin[row].float().tolist(),
                            "commit": commit[row].tolist(),
                            "tokens": tokens[row].tolist(),
                        })

        # the block is done: save its answer tokens and decide which rows are finished
        window_rows = window.tolist()
        starts = answer_start.tolist()
        stopped_rows = find_stopped_rows(window, answer_start).tolist()
        finished_rows = finished.tolist()
        for row in range(batch_size):
            if finished_rows[row]:
                continue
            answers[row].extend(window_rows[row][starts[row]:])
            if stopped_rows[row] or len(answers[row]) >= max_new_tokens:
                finished_rows[row] = True
        finished = torch.tensor(finished_rows, device=device)
        if all(finished_rows):
            break

        # add the block to the cache; its last logit gives the first token of the next block
        logits = forward(model, window, positions, mask, cache, True)
        n_calls += 1
        passes += (~finished).long()
        next_tokens = logits[:, -1, :].argmax(dim=-1)
        if trace:
            unfinished_rows = (~finished).nonzero().flatten().tolist()
            for row, entry in next_token_trace(logits, unfinished_rows, block_index).items():
                traces[row].append(entry)

        cache_length += block_size
        window = torch.full((batch_size, block_size), MASK_ID, dtype=torch.long, device=device)
        window[:, 0] = next_tokens
        answer_start = torch.zeros(batch_size, dtype=torch.long, device=device)
        block_index += 1

    rows = []
    passes = passes.tolist()
    for row in range(batch_size):
        rows.append({
            "token_ids": answers[row],
            "passes": passes[row],
            "trace": traces[row] if trace else None,
        })
    return rows, n_calls
