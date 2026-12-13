from part1.check_sampler import confidence_gap, diagnose, first_different_step, medians_over_commits, same_tokens


def step(confidence, commit, tokens, masked=None, margin=None):
    size = len(confidence)
    return {
        "kind": "sub_block",
        "confidence": confidence,
        "margin": margin or [0.5] * size,
        "masked": masked or [True] * size,
        "commit": commit,
        "tokens": tokens,
    }


def test_same_tokens_compares_the_common_length():
    assert same_tokens([1, 2, 3], [1, 2, 3, 4])
    assert not same_tokens([1, 2, 5], [1, 2, 3, 4])


def test_first_different_step_finds_a_different_commit():
    a = [step([0.9, 0.1], [True, False], [7, 8]), step([0.9, 0.95], [False, True], [7, 9])]
    b = [step([0.9, 0.1], [True, False], [7, 8]), step([0.9, 0.95], [True, True], [7, 9])]
    assert first_different_step(a, b) == 1


def test_first_different_step_finds_a_different_token():
    a = [step([0.9, 0.1], [True, False], [7, 8])]
    b = [step([0.9, 0.1], [True, False], [6, 8])]
    assert first_different_step(a, b) == 0


def test_first_different_step_on_next_token_entries():
    a = [{"kind": "next_token", "token": 5, "margin": 0.01}]
    b = [{"kind": "next_token", "token": 6, "margin": 0.02}]
    assert first_different_step(a, b) == 0


def test_identical_traces_have_no_difference():
    a = [step([0.9, 0.1], [True, False], [7, 8])]
    assert first_different_step(a, list(a)) is None


def test_confidence_gap_uses_masked_positions_only():
    assert abs(confidence_gap(step([0.9, 0.8, 0.5], [True, False, False], [1, 2, 3], masked=[False, True, True])) - 0.3) < 1e-9
    assert confidence_gap(step([0.9, 0.8], [True, False], [1, 2], masked=[True, False])) is None


def test_diagnose_reports_a_threshold_near_tie():
    single = step([0.901, 0.3], [True, False], [7, 8], margin=[0.6, 0.1])
    batch = step([0.899, 0.3], [False, True], [7, 8], margin=[0.6, 0.1])
    details = diagnose(single, batch, threshold=0.9)
    assert details["positions"] == [0, 1]
    assert abs(details["distance_to_tau"] - 0.001) < 1e-9


def test_diagnose_next_token():
    details = diagnose({"kind": "next_token", "token": 5, "margin": 0.004}, {"kind": "next_token", "token": 6, "margin": 0.003}, 0.9)
    assert details["top1_margin"] == 0.004


def test_medians_over_commits():
    traces = [[step([0.95, 0.5], [True, False], [1, 2], margin=[0.8, 0.1]), {"kind": "next_token", "token": 3, "margin": 0.6}]]
    medians = medians_over_commits(traces, threshold=0.9)
    assert abs(medians["top1_margin"] - 0.7) < 1e-9          # median of 0.8 and 0.6
    assert abs(medians["distance_to_tau"] - 0.05) < 1e-9
    assert abs(medians["confidence_gap"] - 0.45) < 1e-9
