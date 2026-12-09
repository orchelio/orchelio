"""The final prompt a model receives.

Two consumers: input-token counting for cost/time, and output-format inference. Must stay identical to
the prompts behind the statistics, or costs and formats drift.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable

SYSTEM_PROMPT_MC = (
    "You are given a multiple-choice question. "
    "Select exactly one UPPERCASE letter from the options. "
    "Output ONLY that letter, no explanation."
)

# byte-identical to the prompt behind the NLP statistics
SYSTEM_PROMPT_CLS_MRPC = (
    "You are an expert sentence classifier. "
    "Your task is to determine if sentence2 is a paraphrase of sentence1. "
    'Respond with only the word "Yes" or "No". Do not explain your reasoning. '
    "Do not repeat the sentences.\n\n"
    "--- EXAMPLES ---\n"
    'sentence1: Amrozi accused his brother, whom he called "the witness", '
    "of deliberately distorting his evidence.\n"
    'sentence2: Referring to him as only "the witness", Amrozi accused his brother '
    "of deliberately distorting his evidence.\n"
    "Answer: Yes\n\n"
    "sentence1: The dates of the visit are being worked out, official sources said.\n"
    "sentence2: The dates of the visit are being worked out, official sources said, "
    "adding that the trip would not be confined to Islamabad.\n"
    "Answer: No\n\n"
    "--- END EXAMPLES ---"
)

SYSTEM_PROMPT_GEN_MATH = (
    "You are an expert math solver. Solve the following math problem step by step. "
    "At the end of your reasoning, output the final numerical answer in the format: "
    "#### NUMBER"
)

# byte-identical to the prompt behind the code statistics — including the trailing space after
# "programmer." (token counts must match)
SYSTEM_PROMPT_CODE = (
    "You are an expert Python programmer. \n"
    "Complete the function based on the docstring provided.\n"
    "Return ONLY the function implementation, no explanations."
)


def parse_choices_cell(cell) -> list:
    """A 'choices' cell is either a list or its repr string; never eval()."""
    if isinstance(cell, (list, tuple)):
        return list(cell)
    try:
        return list(ast.literal_eval(cell))
    except (ValueError, SyntaxError):
        return [str(cell)]


def mc_prompt(stem: str, choices: Iterable, system_prompt: str = SYSTEM_PROMPT_MC) -> str:
    choices = list(choices)
    letters = [chr(ord("A") + j) for j in range(len(choices))]
    lines = [system_prompt, f"Options: {{{', '.join(letters)}}}", str(stem)]
    lines += [f"{L}. {C}" for L, C in zip(letters, choices, strict=True)]
    lines += ["\nAnswer:"]
    return "\n".join(lines)


def code_prompt(stem: str, first_test: str | None = None, system_prompt: str = SYSTEM_PROMPT_CODE) -> str:
    p = f"{system_prompt}\n\n{stem}"
    if first_test:
        p += f"\n\nYour code must pass this test:\n{first_test}"
    return p


def plain_prompt(stem: str, system_prompt: str = "") -> str:
    return "\n".join([system_prompt, str(stem), "\nAnswer:"])


def format_prompts_for_cost(df, ds_key: str) -> list[str]:
    """Evaluation helper: rebuild, per dataset row, the prompt the models received. Kept for the
    regression harness; production builds the prompt from the request's messages instead."""
    prompt_col = None
    for c in ("prompt", "question"):
        if c in df.columns:
            prompt_col = c
            break
    if prompt_col is None and "sentence1" in df.columns:
        df = df.copy()
        s2 = df["sentence2"].fillna("").astype(str) if "sentence2" in df.columns else ""
        df["prompt"] = df["sentence1"].astype(str) + " " + s2
        prompt_col = "prompt"
    if prompt_col is None:
        raise KeyError(f"Cannot find prompt column for {ds_key}")

    prompts: list[str] = []
    if "choices" in df.columns:
        choices_parsed = [parse_choices_cell(c) for c in df["choices"]]
        for (_, row), choices in zip(df.iterrows(), choices_parsed, strict=True):
            prompts.append(mc_prompt(row[prompt_col], choices))
    elif ds_key.startswith("EvalPlus"):
        tests = [parse_choices_cell(t) for t in df["test_list"]] if "test_list" in df.columns else None
        for i, (_, row) in enumerate(df.iterrows()):
            first = tests[i][0] if tests is not None and len(tests[i]) > 0 else None
            prompts.append(code_prompt(row[prompt_col], first))
    else:
        sys_prompt = {"GLUE": SYSTEM_PROMPT_CLS_MRPC, "GSM8K": SYSTEM_PROMPT_GEN_MATH}.get(ds_key, "")
        for _, row in df.iterrows():
            prompts.append(plain_prompt(row[prompt_col], sys_prompt))
    return prompts


def messages_to_prompt(messages: list[dict]) -> str:
    """Production: the text the daemon classifies and counts. System messages first, then the rest,
    joined by blank lines. The executor sends the original messages to the model; this is only the
    daemon's view."""
    system = [m.get("content", "") for m in messages if m.get("role") == "system"]
    rest = [m.get("content", "") for m in messages if m.get("role") != "system"]
    return "\n\n".join([*system, *rest]).strip()


MAX_CLASSIFY_CHARS = 2000   # the classifier's cost grows with length; the first part decides the category


def classification_text(messages: list[dict]) -> str:
    """The text the category dispatcher looks at: **the latest user turn**, capped at MAX_CLASSIFY_CHARS
    (the whole prompt when the request carries no user message at all).

    The dispatcher was trained on bare questions (the question / sentences / code stem, no instructions),
    so anything else in the request pulls the category away from what was actually asked:

      - an instruction prefix ("Answer Yes or No") pulls it towards GENERAL — which is why system
        messages are dropped here (with them, a paraphrase-classification request comes out GENERAL
        instead of NLP);
      - the conversation history does the same, and worse: read up to the cap from the *start* of the
        chat, the oldest turns would decide the category of every later request. A chat that begins
        with a history question and goes on to arithmetic and coding would have all of those turns
        classified GENERAL. The category is used to pick the model, so those requests would go to a
        model chosen for general questions.

    On clear questions the latest turn alone classifies all of them correctly, while the whole
    conversation gets them wrong once the chat is a few turns long. Short follow-ups ("answer?",
    "make it descending") are classified poorly either way, and prepending previous user turns does
    not help, so the simple rule wins.
    """
    users = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
    text = (users[-1] if users else "").strip() or messages_to_prompt(messages)
    return text[:MAX_CLASSIFY_CHARS]


def last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""
