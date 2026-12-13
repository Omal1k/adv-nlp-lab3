from part1.stats import mcnemar_exact, paired_bootstrap


def test_mcnemar_no_discordant_pairs():
    assert mcnemar_exact([True, False], [True, False]) == 1.0


def test_mcnemar_ten_to_zero():
    a = [True] * 10 + [True] * 5
    b = [False] * 10 + [True] * 5
    # 2 * (1/2)^10
    assert abs(mcnemar_exact(a, b) - 2 / 1024) < 1e-12


def test_mcnemar_is_symmetric():
    a = [True, True, True, False, False]
    b = [False, True, False, True, False]
    assert mcnemar_exact(a, b) == mcnemar_exact(b, a)


def test_mcnemar_balanced_is_one():
    assert mcnemar_exact([True, False], [False, True]) == 1.0


def test_bootstrap_difference_and_interval():
    a = [True] * 60 + [False] * 40
    b = [True] * 50 + [False] * 50
    difference, low, high = paired_bootstrap(a, b)
    assert abs(difference - 0.10) < 1e-12
    assert low <= difference <= high


def test_bootstrap_identical_is_zero():
    a = [True, False] * 50
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)
