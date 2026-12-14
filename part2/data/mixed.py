"""One shuffled train set made of the train splits of the other datasets. Same interface as them.

    MixedTrain([Banking77(), TypedDecisions()]).build()   # needs the parts saved, or prepares them
    MixedTrain().load("train")

Splits: train.
"""

from part2.data.base import Dataset, make_rng


class MixedTrain(Dataset):
    name = "mixed"
    split_names = ("train",)

    def __init__(self, parts=(), **kwargs):
        super().__init__(**kwargs)
        self.parts = parts

    def prepare(self):
        train = []
        for part in self.parts:
            train += part.load("train")
        make_rng(self.seed, self.name).shuffle(train)
        self.splits = {"train": train}
