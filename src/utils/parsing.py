"""Tolerant parsing of LLM output for local (Ollama) models.

Small open-weight models don't reliably support tool-calling / structured
output, so the Planner and Coder nodes instead demand a single fenced code
block and we parse it here. Strategy:

1. Regex-extract the fenced block (``` ```json ``` `` / `` ```python ``` ``),
   falling back to any bare fenced block, then to the raw text.
2. For JSON, attempt ``json.loads`` with a single "repair" pass (slice from the
   first ``{`` to the last ``}``) before giving up.
3. ``invoke_with_retry`` re-invokes the model with a corrective nudge up to N
   times, raising ``NodeOutputParseError`` only after exhausting retries.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, List

from langchain_core.messages import BaseMessage, SystemMessage


class NodeOutputParseError(Exception):
    """Raised when an LLM response can't be parsed after all retries.

    Carries the last raw output so callers can surface it in logs.
    """

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


def extract_fenced_block(text: str, lang: str) -> str:
    """Return the contents of the first fenced code block in ``text``.

    Tries an exact language tag (case-insensitive) first, then any fenced
    block, then falls back to the whole stripped text (so a model that forgot
    the fences entirely still has a chance).
    """
    # Exact language tag, e.g. ```json ... ```
    exact = re.search(
        rf"```{re.escape(lang)}\s*\n(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if exact:
        return exact.group(1).strip()

    # Any fenced block: ``` ... ```
    generic = re.search(r"```[a-zA-Z0-9_]*\s*\n(.*?)```", text, re.DOTALL)
    if generic:
        return generic.group(1).strip()

    # No fences at all — return the raw text and let the caller try to parse it.
    return text.strip()


def parse_json_with_repair(raw: str) -> dict:
    """Parse a JSON object, with one lenient repair attempt.

    Raises ``NodeOutputParseError`` if it still can't be parsed.
    """
    block = extract_fenced_block(raw, "json")
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        pass

    # Repair pass: isolate the outermost braces and retry.
    start = block.find("{")
    end = block.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = block[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise NodeOutputParseError("Could not parse JSON from LLM output.", raw_output=raw)


def parse_code_block(raw: str, lang: str = "python") -> str:
    """Extract source code from a fenced block, stripping any surrounding prose."""
    code = extract_fenced_block(raw, lang)
    if not code.strip():
        raise NodeOutputParseError("LLM returned an empty code block.", raw_output=raw)
    return code


def invoke_with_retry(
    llm: Any,
    messages: List[BaseMessage],
    parse_fn: Callable[[str], Any],
    retries: int,
) -> Any:
    """Invoke ``llm`` and parse its output, retrying with a corrective nudge.

    ``parse_fn`` takes the raw string content and returns the parsed value or
    raises ``NodeOutputParseError``. On parse failure we append a system
    reminder and retry, up to ``retries`` additional attempts.
    """
    conversation = list(messages)
    last_raw = ""
    # 1 initial attempt + `retries` retries.
    for attempt in range(retries + 1):
        response = llm.invoke(conversation)
        last_raw = response.content if isinstance(response.content, str) else str(response.content)
        try:
            return parse_fn(last_raw)
        except NodeOutputParseError:
            if attempt >= retries:
                break
            conversation.append(
                SystemMessage(
                    content=(
                        "Your previous response could not be parsed. Respond with "
                        "ONLY the required fenced code block and nothing else — no "
                        "prose before or after the block."
                    )
                )
            )

    raise NodeOutputParseError(
        f"Failed to parse LLM output after {retries + 1} attempt(s).",
        raw_output=last_raw,
    )
