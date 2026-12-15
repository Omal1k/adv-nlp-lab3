"""UAReviews (KSE): Ukrainian reviews of public services as 5-way choices over their intent category.

    UAReviews().build()

Only the test rows are used (evaluation under a change of language, domain and label set; nothing is trained on
them). Every row is a Choice with the five categories as options, in a seeded random order per row, and the
question in English, as for BANKING77 (the readouts were trained with English questions).

Steps of prepare(), in order:
    download_data      KSE-RESEARCH-Group/UAReviews, one file with a `split` column (train / test / challenge)
    keep_test          the 1,737 rows with split == "test"
    build_choices      one sample with the 5 categories in a shuffled order per review

Splits: test.
"""

from datasets import load_dataset

from part2.data.base import Dataset, make_rng

QUESTION = "Which intent does this customer review of a public service express?"
CATEGORIES = [
    "Complaint / Dissatisfaction",
    "Gratitude / Positive Feedback",
    "Neutral Comment",
    "Question / Request for Help",
    "Suggestion / Idea",
]


class UAReviews(Dataset):
    name = "uareviews"
    split_names = ("test",)

    def prepare(self):
        self.download_data()
        self.keep_test()
        self.build_choices()

    def download_data(self):
        self.rows = list(load_dataset("KSE-RESEARCH-Group/UAReviews", split="train"))  # the hub has one split

    def keep_test(self):
        self.rows = sorted((r for r in self.rows if r["split"] == "test"), key=lambda r: r["id"])
        found = {r["final_category"] for r in self.rows}
        assert found == set(CATEGORIES), f"unexpected categories: {sorted(found)}"

    def build_choices(self):
        self.splits = {"test": [self._choice(row) for row in self.rows]}

    def _choice(self, row):
        sample_id = f"{self.name}-test-{row['id']}"
        names = list(CATEGORIES)
        make_rng(self.seed, sample_id).shuffle(names)
        return {
            "id": sample_id,
            "source": self.name,
            "split": "test",
            "context": row["content"],
            "question": QUESTION,
            "options": [{"name": name, "description": None} for name in names],
            "answer": names.index(row["final_category"]),
            "meta": {"label": row["final_category"], "rating": row["rating"], "emotion": row["final_emotion"]},
        }
