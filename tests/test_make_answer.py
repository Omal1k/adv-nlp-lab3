from part1.models import ENDOFTEXT_ID, IM_END_ID, make_answer


class FakeTokenizer:
    """Decodes token ids as their numbers, enough to test the cutting."""

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in token_ids)


def test_cut_at_first_end_token():
    answer = make_answer([1, 2, IM_END_ID, 3], FakeTokenizer(), max_new_tokens=512)
    assert answer == {"response": "1 2", "n_tokens": 2, "finished": True}


def test_endoftext_also_ends_the_answer():
    answer = make_answer([1, ENDOFTEXT_ID, ENDOFTEXT_ID], FakeTokenizer(), max_new_tokens=512)
    assert answer == {"response": "1", "n_tokens": 1, "finished": True}


def test_cut_at_token_limit():
    answer = make_answer([1, 2, 3, IM_END_ID], FakeTokenizer(), max_new_tokens=3)
    assert answer == {"response": "1 2 3", "n_tokens": 3, "finished": False}


def test_empty_answer():
    answer = make_answer([IM_END_ID], FakeTokenizer(), max_new_tokens=512)
    assert answer == {"response": "", "n_tokens": 0, "finished": True}
