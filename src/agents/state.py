"""Shared LangGraph state for the RepoAgent workflow.

``GraphState`` is a plain ``TypedDict`` (LangGraph's most natural state type).
Nodes return partial dicts that LangGraph merges into the running state, so
each field is documented with which node writes it.
"""
from __future__ import annotations

from typing import List, Literal, Optional, TypedDict


class GraphState(TypedDict, total=False):
    # --- Input (set once at invocation) ----------------------------------
    issue_description: str          # the bug report / issue text
    max_retries: int                # copied from config; caps the retry loop

    # --- Retriever node ---------------------------------------------------
    retrieved_snippets: List[dict]  # [{file, name, type, lineno, code, score}]

    # --- Planner node -----------------------------------------------------
    fix_plan: Optional[dict]        # {"target_file": str, "summary": str, "steps": [str]}
    target_file: Optional[str]      # convenience copy of fix_plan["target_file"]

    # --- Coder node -------------------------------------------------------
    modified_file_content: Optional[str]  # full new content written to target_file

    # --- Tester node ------------------------------------------------------
    test_passed: bool
    test_stdout: str
    test_stderr: str
    test_exit_code: Optional[int]

    # --- Loop control -----------------------------------------------------
    iteration: int                  # incremented each time the tester runs
    error: Optional[str]            # last hard error (parse/docker failure)
    final_status: Optional[Literal["success", "failure"]]
