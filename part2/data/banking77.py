"""BANKING77 as 8-way choices, with 17 labels that exist only in test.

    Banking77().build()

Steps of prepare(), in order:
    download_data                  PolyAI/banking77 train and test
    clean_up_labels                'activate_my_card' -> 'activate my card', trailing '?' removed
    split_labels_to_seen_unseen    the 17 UNSEEN_LABELS vs the other 60
    remove_unseen_from_train       train keeps only the seen labels
    split_train_val                90 / 10 of the cleaned train, stratified by label
    split_test_to_seen_unseen      test samples of the 60 labels vs of the 17 labels
    build_choices                  one sample with 8 shuffled options per message
    build_reorderings              val and both test parts again with the options in other orders (for the flip rate)

Splits: train, val, test_seen, test_unseen, and val_reordered, test_seen_reordered, test_unseen_reordered.
"""

from datasets import load_dataset

from part2.data.base import Dataset, make_rng, split_train_val

N_OPTIONS = 8
QUESTION = "Which intent does this banking customer message express?"

UNSEEN_LABELS = [
    "automatic top up", "balance not updated after bank transfer", "beneficiary not allowed",
    "card payment not recognised", "declined cash withdrawal", "exchange rate", "failed transfer",
    "get disposable virtual card", "passcode forgotten", "pending top up", "pending transfer",
    "receiving money", "reverted card payment", "top up reverted", "topping up by card",
    "transfer fee charged", "transfer into account",
]


class Banking77(Dataset):
    name = "banking77"
    split_names = ("train", "val", "test_seen", "test_unseen")
    reorder_splits = ("val", "test_seen", "test_unseen")

    def prepare(self):
        self.download_data()
        self.clean_up_labels()
        self.split_labels_to_seen_unseen()
        self.remove_unseen_from_train()
        self.split_train_val()
        self.split_test_to_seen_unseen()
        self.build_choices()
        self.build_reorderings()

    def download_data(self):
        raw = load_dataset("PolyAI/banking77")
        self.label_names = list(raw["train"].features["label"].names)
        self.rows = {
            split: [{"index": i, "text": r["text"], "label": self.label_names[r["label"]]}
                    for i, r in enumerate(raw[split])]
            for split in ("train", "test")
        }

    def clean_up_labels(self):
        clean = lambda name: name.replace("_", " ").rstrip("?").strip()
        self.label_names = [clean(name) for name in self.label_names]
        for rows in self.rows.values():
            for row in rows:
                row["label"] = clean(row["label"])

    def split_labels_to_seen_unseen(self):
        self.unseen_labels = sorted(UNSEEN_LABELS)
        missing = set(self.unseen_labels) - set(self.label_names)
        assert not missing, f"not BANKING77 labels: {sorted(missing)}"
        self.seen_labels = sorted(set(self.label_names) - set(self.unseen_labels))
        assert (len(self.seen_labels), len(self.unseen_labels)) == (60, 17)

    def remove_unseen_from_train(self):
        self.rows["train"] = [r for r in self.rows["train"] if r["label"] in self.seen_labels]

    def split_train_val(self):
        rng = make_rng(self.seed, self.name, "train_val")
        self.rows["train"], self.rows["val"] = split_train_val(self.rows["train"], rng, key=lambda r: r["label"])

    def split_test_to_seen_unseen(self):
        test = self.rows.pop("test")
        self.rows["test_seen"] = [r for r in test if r["label"] in self.seen_labels]
        self.rows["test_unseen"] = [r for r in test if r["label"] in self.unseen_labels]

    def build_choices(self):
        # a seen answer is only offered with seen labels, an unseen one only with unseen labels
        pools = {"train": self.seen_labels, "val": self.seen_labels,
                 "test_seen": self.seen_labels, "test_unseen": self.unseen_labels}
        self.splits = {
            split: [self._choice(split, row, pools[split]) for row in sorted(self.rows[split], key=lambda r: r["index"])]
            for split in self.split_names
        }

    def _choice(self, split, row, pool):
        sample_id = f"{self.name}-{split}-{row['index']}"
        rng = make_rng(self.seed, sample_id)
        names = rng.sample([label for label in pool if label != row["label"]], N_OPTIONS - 1) + [row["label"]]
        rng.shuffle(names)
        return {
            "id": sample_id,
            "source": self.name,
            "split": split,
            "context": row["text"],
            "question": QUESTION,
            "options": [{"name": name, "description": None} for name in names],
            "answer": names.index(row["label"]),
            "meta": {"label": row["label"]},
        }
