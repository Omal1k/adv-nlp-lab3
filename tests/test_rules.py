import torch

from part1.sampler import IM_END_ID, MASK_ID, find_stopped_rows, select_positions


def run(rule, confidence, masked, k=1, threshold=0.9, margin=None, random_scores=None):
    confidence = torch.tensor([confidence])
    masked = torch.tensor([masked])
    if margin is not None:
        margin = torch.tensor([margin])
    if random_scores is not None:
        random_scores = torch.tensor([random_scores])
    commit = select_positions(rule, confidence, margin, masked, k, threshold, random_scores)
    return commit[0].tolist()


ALL = [True, True, True, True]


# ---------- threshold ----------

def test_threshold_commits_everything_above_tau():
    assert run("threshold", [0.95, 0.5, 0.92, 0.1], ALL) == [True, False, True, False]


def test_threshold_always_commits_the_most_confident():
    assert run("threshold", [0.3, 0.5, 0.2, 0.1], ALL) == [False, True, False, False]


def test_threshold_ignores_positions_that_are_not_masked():
    assert run("threshold", [0.99, 0.5, 0.2, 0.1], [False, True, True, True]) == [False, True, False, False]


def test_threshold_one_commits_one_position():
    assert run("threshold", [1.0, 0.5, 1.0, 0.1], ALL, threshold=1.0) == [True, False, False, False]


def test_row_without_step_commits_nothing():
    assert run("threshold", [0.99, 0.5, 0.2, 0.1], [False] * 4) == [False] * 4


# ---------- fixed k ----------

def test_low_confidence_takes_k_most_confident():
    assert run("low_confidence", [0.3, 0.9, 0.2, 0.8], ALL, k=2) == [False, True, False, True]


def test_low_confidence_k1_equals_threshold_one_on_ties():
    confidence = [0.4, 0.7, 0.7, 0.1]
    assert run("low_confidence", confidence, ALL, k=1) == run("threshold", confidence, ALL, threshold=1.0)


def test_k_larger_than_masked_commits_all_masked():
    assert run("low_confidence", [0.3, 0.9, 0.2, 0.8], [True, False, True, False], k=4) == [True, False, True, False]


def test_margin_uses_the_margin_not_the_confidence():
    commit = run("margin", [0.9, 0.5, 0.5, 0.5], ALL, k=1, margin=[0.1, 0.4, 0.0, 0.0])
    assert commit == [False, True, False, False]


def test_random_uses_the_random_scores():
    commit = run("random", [0.9, 0.9, 0.9, 0.9], ALL, k=2, random_scores=[0.1, 0.7, 0.9, 0.2])
    assert commit == [False, True, True, False]


# ---------- stopping ----------

def test_stop_when_im_end_has_no_mask_before_it():
    window = torch.tensor([[5, 6, IM_END_ID, MASK_ID]])
    assert find_stopped_rows(window, torch.tensor([0])).tolist() == [True]


def test_no_stop_while_a_mask_comes_before_im_end():
    window = torch.tensor([[5, MASK_ID, IM_END_ID, 7]])
    assert find_stopped_rows(window, torch.tensor([0])).tolist() == [False]


def test_im_end_in_the_prompt_part_does_not_stop():
    window = torch.tensor([[IM_END_ID, 9, 5, MASK_ID]])
    assert find_stopped_rows(window, torch.tensor([2])).tolist() == [False]


def test_no_im_end_no_stop():
    window = torch.tensor([[5, 6, 7, 8]])
    assert find_stopped_rows(window, torch.tensor([0])).tolist() == [False]
