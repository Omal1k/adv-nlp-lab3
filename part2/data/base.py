"""What every dataset of part 2 shares: the sample format, the splitting helper and the disk layout.

A sample is a dict:

    id        unique string
    source    "banking77" or "typed_decisions"
    split     the split it belongs to
    context   the text to decide about
    question  what is asked about the context
    options   list of {"name": str, "description": str | None}, in the order shown to the model
    answer    index of the correct option in `options`
    meta      source specific extras

Every evaluation split (val, test) also has a "<split>_reordered" file: the same samples with the options in
another order, used for the flip rate. Records of it have the same format, plus in `meta`:
    reorder_of    id of the original sample
    variant       1, 2, ...
    permutation   new_options[i] = options[permutation[i]]
"""

import json
import random
from collections import defaultdict
from pathlib import Path

FILES_DIR = Path(__file__).resolve().parents[2] / "data" / "part2"
SEED = 1234
VAL_FRACTION = 0.1


def render_option(option):
    """'name:description', or just 'name' when there is no description."""
    if option["description"]:
        return f"{option['name']}:{option['description']}"
    return option["name"]


def split_train_val(items, rng, key=None, val_fraction=VAL_FRACTION):
    """Shuffle and split into (train, val). With `key`, every group of equal key is split on its own."""
    groups = defaultdict(list)
    for item in items:
        groups[key(item) if key else None].append(item)
    train, val = [], []
    for group_key in sorted(groups, key=str):
        group = groups[group_key]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction))
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def reorder_sample(sample, permutation, variant):
    """The same sample with the options in a new order; `answer` follows the correct option."""
    return {
        **sample,
        "id": f"{sample['id']}~r{variant}",
        "split": f"{sample['split']}_reordered",
        "options": [sample["options"][i] for i in permutation],
        "answer": permutation.index(sample["answer"]),
        "meta": {**sample["meta"], "reorder_of": sample["id"], "variant": variant, "permutation": permutation},
    }


def make_permutations(n_options, answer, n_variants, rng):
    """Up to `n_variants` permutations of the options of one sample, all different from each other.

    Each one is not the identity and puts the correct option on a position no earlier variant (or the original
    order) used, so that every variant really moves the answer. The first variant is the reversal when that
    moves the answer (it does not for the middle option of an odd count), the others are random.
    With few options there is room for fewer variants: two options give one (the swap).
    """
    n_variants = min(n_variants, n_options - 1)
    used_positions, permutations = {answer}, []
    while len(permutations) < n_variants:
        permutation = list(range(n_options))
        if not permutations and n_options - 1 - answer != answer:
            permutation.reverse()
        else:
            rng.shuffle(permutation)
        position = permutation.index(answer)
        if position in used_positions:
            continue
        used_positions.add(position)
        permutations.append(permutation)
    return permutations


class Dataset:
    """Interface of all datasets: prepare() builds `self.splits`, save() writes them, load(split) reads one back."""

    name = None
    split_names = ()
    reorder_splits = ()  # splits that get a "<split>_reordered" file
    n_reorder_variants = 2

    def __init__(self, seed=SEED, files_dir=FILES_DIR):
        self.seed = seed
        self.dir = Path(files_dir) / self.name
        self.splits = {}  # split name -> list of samples
        self.reordered = {}  # split name -> reordered copies of its samples

    def prepare(self):
        raise NotImplementedError

    def build_reorderings(self):
        """For every sample of the reorder splits, `n_reorder_variants` copies with the options in another order."""
        self.reordered = {}
        for split in self.reorder_splits:
            self.reordered[split] = []
            for sample in self.splits[split]:
                rng = make_rng(self.seed, sample["id"], "reorder")
                permutations = make_permutations(len(sample["options"]), sample["answer"], self.n_reorder_variants, rng)
                for variant, permutation in enumerate(permutations, start=1):
                    self.reordered[split].append(reorder_sample(sample, permutation, variant))

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        files = {**self.splits, **{f"{split}_reordered": samples for split, samples in self.reordered.items()}}
        for name, samples in files.items():
            with open(self.dir / f"{name}.jsonl", "w") as f:
                for sample in samples:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def load(self, split):
        """One saved file: "val", "test_seen", ... or "val_reordered", ..."""
        with open(self.dir / f"{split}.jsonl") as f:
            return [json.loads(line) for line in f]

    def build(self):
        """prepare + save."""
        self.prepare()
        self.save()
        return self


def make_rng(seed, *parts):
    """A random generator of its own for one thing, stable across runs and independent of the order of calls."""
    return random.Random("/".join(str(p) for p in (seed, *parts)))
