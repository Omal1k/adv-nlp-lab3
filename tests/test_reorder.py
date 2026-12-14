import random

from part2.data.base import make_permutations, reorder_sample


def sample(n, answer):
    return {"id": "s", "source": "x", "split": "val", "context": "c", "question": "q",
            "options": [{"name": f"o{i}", "description": None} for i in range(n)], "answer": answer, "meta": {"a": 1}}


def test_reorder_sample_follows_the_answer():
    s = sample(4, 1)
    r = reorder_sample(s, [3, 2, 1, 0], 1)
    assert r["options"][r["answer"]]["name"] == "o1" and r["answer"] == 2
    assert r["id"] == "s~r1" and r["split"] == "val_reordered"
    assert r["meta"] == {"a": 1, "reorder_of": "s", "variant": 1, "permutation": [3, 2, 1, 0]}
    assert s["answer"] == 1 and s["options"][0]["name"] == "o0"  # the original is untouched


def test_permutations_move_the_answer_and_differ():
    for n in (3, 4, 5, 8):
        for answer in range(n):
            perms = make_permutations(n, answer, 2, random.Random(0))
            assert len(perms) == 2 and perms[0] != perms[1]
            positions = [answer] + [p.index(answer) for p in perms]
            assert len(set(positions)) == 3 and all(sorted(p) == list(range(n)) for p in perms)


def test_first_variant_is_the_reversal_when_it_moves_the_answer():
    assert make_permutations(8, 2, 2, random.Random(0))[0] == list(range(8))[::-1]
    assert make_permutations(5, 2, 2, random.Random(0))[0] != list(range(5))[::-1]  # the middle one stays put


def test_two_options_have_one_variant_the_swap():
    assert make_permutations(2, 0, 2, random.Random(0)) == [[1, 0]]


def test_same_seed_same_permutations():
    assert make_permutations(8, 3, 2, random.Random("a")) == make_permutations(8, 3, 2, random.Random("a"))
