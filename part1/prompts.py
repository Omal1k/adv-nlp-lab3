"""Prompts shared by both models.

Both models get the same system prompt and the same user messages, and the
prompt text is always built with ONE tokenizer (the parent's), so the chat
template is the same for both. The two templates only differ in the default
system prompt, which we never use because we always pass our own.
"""

SYSTEM_PROMPT = "You are a helpful assistant."

GSM8K_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. "
    "Write the whole function in one ```python code block."
)


def gsm8k_message(question):
    return question + "\n" + GSM8K_INSTRUCTION


def humaneval_message(function_prompt):
    # function_prompt is the HumanEval "prompt": imports, signature and docstring
    return HUMANEVAL_INSTRUCTION + "\n\n```python\n" + function_prompt + "```"


def build_prompt(tokenizer, user_message):
    """Return the chat prompt as text, ending where the assistant starts."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
