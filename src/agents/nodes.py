"""LangGraph nodes: Retriever, Planner, Coder, Tester.

Each node is a function ``(state: GraphState) -> dict`` returning the partial
state update LangGraph merges in. The Planner and Coder use a local Ollama
model via ``ChatOllama`` with strict fenced-block prompting (see
``src/utils/parsing.py``) since small open models don't reliably support
tool-calling / structured output.
"""
from __future__ import annotations

import json
import os
from typing import List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from src.agents.state import GraphState
from src.llm import build_llm
from src.tools.codebase_rag import query_codebase
from src.tools.sandbox import RepoAgentSandboxError, run_tests_in_sandbox
from src.utils.fileio import read_file, write_file_atomic
from src.utils.logger import get_logger
from src.utils.parsing import (
    NodeOutputParseError,
    invoke_with_retry,
    parse_code_block,
    parse_json_with_repair,
)

logger = get_logger(__name__)


def _get_llm() -> BaseChatModel:
    """Construct the chat model for the configured provider (ollama | gemini)."""
    return build_llm()


def _format_snippets(snippets: List[dict]) -> str:
    """Render retrieved code chunks into a readable prompt block."""
    if not snippets:
        return "(no relevant snippets retrieved)"
    parts = []
    for s in snippets:
        parts.append(
            f"# File: {s['file']} | {s['type']} `{s['name']}` "
            f"(line {s['lineno']}, score {s['score']})\n{s['code']}"
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
def retriever_node(state: GraphState) -> dict:
    """Fetch code chunks relevant to the issue (plus any prior failure logs)."""
    query = state["issue_description"]
    # On a retry, fold the last failure output into the query so retrieval can
    # surface code implicated by the traceback.
    prior_err = state.get("test_stderr") or ""
    if prior_err:
        query = f"{query}\n\nTest failure details:\n{prior_err}"

    snippets = query_codebase(query)
    logger.info("Retriever fetched %d snippet(s).", len(snippets))
    return {"retrieved_snippets": snippets}


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
_PLANNER_SYSTEM = (
    "You are a senior Python engineer diagnosing a failing test. You will be "
    "given a bug report and relevant code snippets from the repository. Think "
    "briefly, then end your response with EXACTLY one fenced JSON block "
    "containing an object with this exact schema and no other keys:\n"
    '{"target_file": "<path relative to the repo root, e.g. calculator.py>", '
    '"summary": "<one sentence describing the fix>", '
    '"steps": ["<step 1>", "<step 2>"]}\n'
    "Do not include comments in the JSON. Output nothing after the closing "
    "```."
)


def planner_node(state: GraphState) -> dict:
    """Reason over the issue + retrieved code and emit a structured fix plan."""
    snippets_block = _format_snippets(state.get("retrieved_snippets", []))
    retry_block = ""
    if state.get("test_stderr") or state.get("test_stdout"):
        retry_block = (
            "\n\nA previous fix attempt still failed. Test output was:\n"
            f"STDOUT:\n{state.get('test_stdout', '')}\n"
            f"STDERR:\n{state.get('test_stderr', '')}\n"
            "Revise the plan to address this."
        )

    human = (
        f"Issue:\n{state['issue_description']}\n\n"
        f"Relevant code:\n{snippets_block}{retry_block}"
    )
    messages = [SystemMessage(content=_PLANNER_SYSTEM), HumanMessage(content=human)]

    llm = _get_llm()
    try:
        plan = invoke_with_retry(
            llm, messages, parse_json_with_repair, settings.parse_retry_count
        )
    except NodeOutputParseError as exc:
        logger.error("Planner failed to produce a valid plan: %s", exc)
        # Treat as a failed iteration rather than crashing the graph.
        return {
            "error": f"Planner parse failure: {exc}",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": f"[planner-error] {exc}\nraw output:\n{exc.raw_output}",
        }
    except Exception as exc:  # LLM/connection error (e.g. Ollama unreachable)
        logger.error("Planner LLM call failed: %s", exc)
        return {
            "error": f"Planner LLM error: {exc}",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": (
                f"[planner-error] LLM call failed: {exc}. "
                "Is Ollama running and the model pulled?"
            ),
        }

    target_file = plan.get("target_file")
    logger.info("Planner target=%s summary=%s", target_file, plan.get("summary"))
    # Clear any error from a prior failed iteration so the Coder/Tester proceed.
    return {"fix_plan": plan, "target_file": target_file, "error": None}


# ---------------------------------------------------------------------------
# Coder
# ---------------------------------------------------------------------------
_CODER_SYSTEM = (
    "You are a precise code-editing engine. You will receive the full current "
    "content of a file and a fix plan. Output ONLY the complete, corrected file "
    "content inside one fenced ```python block. Do not include explanations, "
    "change notes, or any text outside the fenced block. The block must contain "
    "the ENTIRE file, not a diff or a snippet."
)


def coder_node(state: GraphState) -> dict:
    """Apply the fix plan by rewriting the target file's full content."""
    # The Planner clears `error` on success and sets it on failure, so an error
    # here means the Planner failed this iteration — skip straight to testing
    # (which will also skip, letting the router count the failed attempt).
    if state.get("error"):
        return {}

    fix_plan = state.get("fix_plan") or {}
    target_file = state.get("target_file") or fix_plan.get("target_file")
    if not target_file:
        return {
            "error": "Coder has no target_file to edit.",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": "[coder-error] No target_file in plan.",
        }

    abs_path = os.path.join(settings.test_bed_dir, target_file)
    # Read fresh from disk rather than trusting possibly-stale state.
    try:
        current_content = read_file(abs_path)
    except OSError as exc:
        return {
            "error": f"Coder could not read target file: {exc}",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": f"[coder-error] Cannot read {target_file}: {exc}",
        }

    retry_block = ""
    if state.get("test_stderr"):
        retry_block = f"\n\nTest failure output from the last attempt:\n{state['test_stderr']}"

    human = (
        f"Target file: {target_file}\n\n"
        f"Current content:\n{current_content}\n\n"
        f"Fix plan:\n{json.dumps(fix_plan, indent=2)}{retry_block}"
    )
    messages = [SystemMessage(content=_CODER_SYSTEM), HumanMessage(content=human)]

    llm = _get_llm()
    try:
        new_content = invoke_with_retry(
            llm, messages, parse_code_block, settings.parse_retry_count
        )
    except NodeOutputParseError as exc:
        logger.error("Coder failed to produce valid code: %s", exc)
        return {
            "error": f"Coder parse failure: {exc}",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": f"[coder-error] {exc}",
        }
    except Exception as exc:  # LLM/connection error (e.g. Ollama unreachable)
        logger.error("Coder LLM call failed: %s", exc)
        return {
            "error": f"Coder LLM error: {exc}",
            "test_passed": False,
            "iteration": state.get("iteration", 0) + 1,
            "test_stderr": (
                f"[coder-error] LLM call failed: {exc}. "
                "Is Ollama running and the model pulled?"
            ),
        }

    write_file_atomic(abs_path, new_content)
    logger.info("Coder wrote %d chars to %s", len(new_content), target_file)
    return {"modified_file_content": new_content, "error": None}


# ---------------------------------------------------------------------------
# Tester
# ---------------------------------------------------------------------------
def tester_node(state: GraphState) -> dict:
    """Run the test bed's pytest suite in the Docker sandbox."""
    # If an earlier node already failed this iteration, don't run tests — just
    # pass the failure through (iteration was already incremented there).
    if state.get("error"):
        return {"test_passed": False}

    try:
        result = run_tests_in_sandbox()
    except RepoAgentSandboxError as exc:
        logger.error("Sandbox error: %s", exc)
        return {
            "test_passed": False,
            "test_stderr": str(exc),
            "test_exit_code": None,
            "iteration": state.get("iteration", 0) + 1,
            "error": str(exc),
        }

    passed = result["exit_code"] == 0
    logger.info(
        "Tester exit_code=%s passed=%s timed_out=%s",
        result["exit_code"],
        passed,
        result["timed_out"],
    )
    return {
        "test_passed": passed,
        "test_stdout": result["stdout"],
        "test_stderr": result["stderr"],
        "test_exit_code": result["exit_code"],
        "iteration": state.get("iteration", 0) + 1,
        "error": None,
    }
