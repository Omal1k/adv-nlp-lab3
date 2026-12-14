"""Typed Decisions: one sample per choice / noul question of a state.

    TypedDecisions().build()

Steps of prepare(), in order:
    download_data                  LocalLLaMA/typed-decisions, config "all", original train / test
    split_train_val                90 / 10 of train, by state (so questions of one state stay together)
    keep_choice_and_noul           one sample per choice or noul question, score questions are dropped
    format_options                 options as name + description; noul true / false become yes / no
    build_reorderings              val and test again with the options in other orders (for the flip rate)

Splits: train, val, test, and val_reordered, test_reordered.
"""

import json

from datasets import load_dataset

from part2.data.base import Dataset, make_rng, split_train_val

QUESTION_TYPES = ("choice", "noul")
NOUL_NAMES = {"true": "yes", "false": "no"}  # yes goes first


class TypedDecisions(Dataset):
    name = "typed_decisions"
    split_names = ("train", "val", "test")
    reorder_splits = ("val", "test")

    def prepare(self):
        self.download_data()
        self.split_train_val()
        self.keep_choice_and_noul()
        self.format_options()
        self.build_reorderings()

    def download_data(self):
        raw = load_dataset("LocalLLaMA/typed-decisions", "all")
        self.rows = {split: list(raw[split]) for split in ("train", "test")}

    def split_train_val(self):
        rng = make_rng(self.seed, self.name, "train_val")
        self.rows["train"], self.rows["val"] = split_train_val(self.rows["train"], rng, key=lambda r: r["workflow"])

    def keep_choice_and_noul(self):
        self.questions = {}  # split -> [(row, question key, question, gold)]
        for split in self.split_names:
            self.questions[split] = []
            for row in sorted(self.rows[split], key=lambda r: r["id"]):
                questions, gold = json.loads(row["questions"]), json.loads(row["gold"])
                for key in sorted(questions):
                    if questions[key]["type"] in QUESTION_TYPES:
                        self.questions[split].append((row, key, questions[key], gold[key]))

    def format_options(self):
        self.splits = {
            split: [self._sample(split, *item) for item in self.questions[split]]
            for split in self.split_names
        }

    def _sample(self, split, row, key, question, gold):
        criteria = question.get("criteria") or {}  # some noul questions have no descriptions at all
        if question["type"] == "noul":
            rename = NOUL_NAMES
            names = ["true", "false"]
        else:
            rename = {name: name for name in criteria}
            names = list(criteria)
        options = [{"name": rename[n], "description": criteria.get(n) or None} for n in names]
        return {
            "id": f"{self.name}-{split}-{row['id']}-{key}",
            "source": self.name,
            "split": split,
            "context": row["state"],
            "question": question["instructions"],
            "options": options,
            "answer": names.index(gold["label"]),
            "meta": {"row_id": row["id"], "workflow": row["workflow"], "key": key, "type": question["type"],
                     "probabilities": {rename[n]: p for n, p in gold["probabilities"].items()}},
        }
