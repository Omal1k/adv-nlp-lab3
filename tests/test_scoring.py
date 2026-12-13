from part1.scoring import (
    accuracy_with_ci,
    extract_code,
    extract_gsm8k_answer,
    find_last_boxed,
    is_correct,
    parse_gsm8k_gold,
)


# ---------- GSM8K gold ----------

def test_gold_is_number_after_hashes():
    assert parse_gsm8k_gold("She pays 5 * 2 = <<5*2=10>>10 dollars.\n#### 10") == "10"


def test_gold_with_thousands_separator():
    assert parse_gsm8k_gold("...\n#### 1,250") == "1250"


def test_gold_negative():
    assert parse_gsm8k_gold("...\n#### -3") == "-3"


# ---------- \boxed{} ----------

def test_boxed_simple():
    assert find_last_boxed("so \\boxed{42}.") == "42"


def test_boxed_nested_braces():
    assert find_last_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


def test_last_boxed_wins():
    assert find_last_boxed("\\boxed{1} then \\boxed{2}") == "2"


def test_unclosed_boxed_is_none():
    assert find_last_boxed("the answer is \\boxed{4") is None


def test_no_boxed_is_none():
    assert find_last_boxed("the answer is 4") is None


# ---------- GSM8K prediction ----------

def test_answer_from_boxed():
    assert extract_gsm8k_answer("5 + 6 = 11, so \\boxed{11}") == "11"


def test_boxed_beats_later_numbers():
    assert extract_gsm8k_answer("\\boxed{11}. Check: 11 - 5 = 6") == "11"


def test_boxed_with_currency_and_separator():
    assert extract_gsm8k_answer("\\boxed{\\$1,200}") == "1200"


def test_boxed_with_unit_text():
    assert extract_gsm8k_answer("\\boxed{18 \\text{ dollars}}") == "18"


def test_boxed_with_unit_that_has_a_digit():
    assert extract_gsm8k_answer("\\boxed{1,000 m^2}") == "1000"


def test_boxed_with_latex_separator():
    assert extract_gsm8k_answer("\\boxed{1{,}000}") == "1000"


def test_boxed_percent():
    assert extract_gsm8k_answer("\\boxed{25\\%}") == "25"


def test_boxed_without_number_is_none():
    assert extract_gsm8k_answer("\\boxed{\\text{no answer}} 7") is None


def test_last_number_without_boxed():
    assert extract_gsm8k_answer("First 3 apples, then 4, total is 7.") == "7"


def test_last_number_with_separator():
    assert extract_gsm8k_answer("The total is $2,500.") == "2500"


def test_list_with_commas_is_not_merged():
    assert extract_gsm8k_answer("values 1, 2, 3") == "3"


def test_unclosed_boxed_falls_back_to_last_number():
    assert extract_gsm8k_answer("so 12 and \\boxed{1") == "1"


def test_empty_answer():
    assert extract_gsm8k_answer("") is None


# ---------- comparison ----------

def test_numbers_compared_as_numbers():
    assert is_correct("18.00", "18")
    assert is_correct("-3", "-3")
    assert not is_correct("17", "18")
    assert not is_correct(None, "18")


# ---------- HumanEval code ----------

def test_first_python_block():
    response = "Here:\n```python\ndef f():\n    return 1\n```\nand\n```python\nprint(2)\n```"
    assert extract_code(response) == "def f():\n    return 1\n"


def test_py_tag_and_plain_fence():
    assert extract_code("```py\nx = 1\n```") == "x = 1\n"
    assert extract_code("```\nx = 1\n```") == "x = 1\n"


def test_other_language_block_is_skipped():
    response = "```bash\nls\n```\n```python\nx = 1\n```"
    assert extract_code(response) == "x = 1\n"


def test_no_block_gives_whole_answer():
    assert extract_code("def f():\n    return 1") == "def f():\n    return 1"


def test_unclosed_block_gives_whole_answer():
    response = "```python\ndef f():\n    return"
    assert extract_code(response) == response


# ---------- statistics ----------

def test_accuracy_with_ci():
    accuracy, half_width = accuracy_with_ci([True] * 150 + [False] * 150)
    assert accuracy == 0.5
    assert abs(half_width - 0.0566) < 1e-3  # about +-5.7 points on 300 problems
