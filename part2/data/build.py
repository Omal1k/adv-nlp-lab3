"""python -m part2.data.build  -> files/banking77, files/typed_decisions, files/mixed"""

from part2.data import Banking77, MixedTrain, TypedDecisions

if __name__ == "__main__":
    parts = [Banking77().build(), TypedDecisions().build()]
    mixed = MixedTrain(parts).build()
    for dataset in (*parts, mixed):
        print(dataset.name, {split: len(samples) for split, samples in dataset.splits.items()})
