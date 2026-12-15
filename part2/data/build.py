"""python -m part2.data.build  -> data/part2/banking77, typed_decisions, mixed, uareviews"""

from part2.data import Banking77, MixedTrain, TypedDecisions, UAReviews

if __name__ == "__main__":
    parts = [Banking77().build(), TypedDecisions().build()]
    mixed = MixedTrain(parts).build()
    uareviews = UAReviews().build()  # evaluation only
    for dataset in (*parts, mixed, uareviews):
        print(dataset.name, {split: len(samples) for split, samples in dataset.splits.items()})
