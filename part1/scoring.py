"""One scoring rule for both models.

GSM8K: the answer is the content of the last \\boxed{...}; if there is no
\\boxed{}, it is the last number in the answer. Before comparing, thousands
separators, currency signs and units are removed and both values are compared
as numbers.

HumanEval: the code is the first fenced Python block of the answer; if there
is none, it is the whole answer.
"""

import math
import re

# an optional minus, digits, and an optional decimal part: -12, 3, 4.50
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")

# a comma between digits followed by exactly three digits: 1,234,567
THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

# signs that are removed before reading a number ("\$" and "\%" come from LaTeX)
SIGNS_TO_REMOVE = ["\\$", "$", "€", "£", "₴", "\\%", "%"]

# languages after ``` that count as a Python block ("" is a fence without a language)
PYTHON_FENCE_LANGUAGES = ["python", "py", "python3", ""]


# ---------- GSM8K ----------

def parse_gsm8k_gold(solution):
    """The gold answer is the number after '####' at the end of the solution."""
    final_part = solution.split("####")[-1]
    numbers = NUMBER_PATTERN.findall(clean_number_text(final_part))
    return numbers[0]


def clean_number_text(text):
    """Remove thousands separators and currency / percent signs."""
    text = text.replace("{,}", ",")  # LaTeX writes 1{,}000
    text = THOUSANDS_SEPARATOR.sub("", text)
    for sign in SIGNS_TO_REMOVE:
        text = text.replace(sign, "")
    return text


def find_last_boxed(text):
    """Return the content of the last \\boxed{...}, or None.

    Braces are counted, so \\boxed{\\frac{1}{2}} gives \\frac{1}{2}.
    An unclosed \\boxed{ (an answer cut at 512 tokens) gives None.
    """
    start = text.rfind("\\boxed{")
    if start == -1:
        return None

    content_start = start + len("\\boxed{")
    depth = 1
    for i in range(content_start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:i]
    return None


def extract_gsm8k_answer(response):
    """Return the predicted number as a string, or None.

    Inside \\boxed{} we take the FIRST number, so that units after the number
    are dropped ("18 \\text{ dollars}" -> 18, "1,000 m^2" -> 1000).
    Without \\boxed{} we take the LAST number of the whole answer.
    """
    boxed = find_last_boxed(response)
    if boxed is not None:
        numbers = NUMBER_PATTERN.findall(clean_number_text(boxed))
        if len(numbers) == 0:
            return None
        return numbers[0]

    numbers = NUMBER_PATTERN.findall(clean_number_text(response))
    if len(numbers) == 0:
        return None
    return numbers[-1]


def is_correct(predicted, gold):
    """Compare as numbers, so that 18, 18.0 and 18.00 are the same answer."""
    if predicted is None:
        return False
    return abs(float(predicted) - float(gold)) < 1e-6


# ---------- HumanEval ----------

def extract_code(response):
    """Return the first ```python block (also ```py or ``` without a language).

    We walk over the lines and remember whether we are inside a block, so the
    closing fence of another block (```bash ... ```) is never taken as an
    opening one. An unclosed block (an answer cut at 512 tokens) does not count.
    """
    inside_python_block = False
    inside_other_block = False
    code_lines = []

    for line in response.split("\n"):
        stripped = line.strip()
        is_fence = stripped.startswith("```")

        if inside_python_block:
            if is_fence:
                return "\n".join(code_lines) + "\n"
            code_lines.append(line)
        elif inside_other_block:
            if is_fence:
                inside_other_block = False
        elif is_fence:
            language = stripped[3:].strip().lower()
            if language in PYTHON_FENCE_LANGUAGES:
                inside_python_block = True
            else:
                inside_other_block = True

    return response


# ---------- statistics ----------

def accuracy_with_ci(correct_flags):
    """Accuracy and the half-width of its 95% normal-approximation interval."""
    n = len(correct_flags)
    accuracy = sum(correct_flags) / n
    half_width = 1.96 * math.sqrt(accuracy * (1 - accuracy) / n)
    return accuracy, half_width
