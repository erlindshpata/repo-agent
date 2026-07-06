"""RepoAgent entry point.

Refreshes the codebase index over ``test_bed/``, then runs the LangGraph fix
loop against a hardcoded example issue, and prints a clean final report.

Usage::

    python main.py                       # uses the default example issue
    python main.py "Fix ... in foo.py"   # supply your own issue text
"""
from __future__ import annotations

import sys

from config import settings
from src.agents.graph import build_graph
from src.agents.state import GraphState
from src.tools.codebase_rag import build_index
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)

DEFAULT_ISSUE = "Fix the bug in calculator.py where it fails the unit test."


def _print_final_report(state: GraphState, issue: str) -> None:
    """Pretty-print the outcome without leaking any raw traceback."""
    passed = bool(state.get("test_passed"))
    iterations = state.get("iteration", 0)
    plan = state.get("fix_plan") or {}

    print("\n" + "=" * 70)
    print("RepoAgent — Final Report")
    print("=" * 70)
    print(f"Issue        : {issue}")
    print(f"Iterations   : {iterations}")
    if plan:
        print(f"Target file  : {plan.get('target_file', '?')}")
        print(f"Fix summary  : {plan.get('summary', '?')}")

    if passed:
        print(f"\n[SUCCESS] Tests passed after {iterations} iteration(s).")
    else:
        print(f"\n[FAILURE] Tests still failing after {iterations} iteration(s).")
        if state.get("error"):
            print(f"Last error   : {state['error']}")

    print("\n--- Last test stdout ---")
    print(state.get("test_stdout", "").strip() or "(none)")
    print("\n--- Last test stderr ---")
    print(state.get("test_stderr", "").strip() or "(none)")
    print("=" * 70)


def main() -> int:
    configure_logging()
    issue = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ISSUE

    logger.info("Refreshing codebase index over %s ...", settings.test_bed_dir)
    build_index()

    graph = build_graph()

    initial_state: GraphState = {
        "issue_description": issue,
        "max_retries": settings.max_retries,
        "retrieved_snippets": [],
        "fix_plan": None,
        "target_file": None,
        "modified_file_content": None,
        "test_passed": False,
        "test_stdout": "",
        "test_stderr": "",
        "test_exit_code": None,
        "iteration": 0,
        "error": None,
        "final_status": None,
    }

    logger.info("Invoking RepoAgent graph for issue: %s", issue)
    try:
        final_state = graph.invoke(initial_state)
    except Exception as exc:  # last-resort guard: never dump a raw traceback
        logger.exception("RepoAgent encountered an internal error.")
        print(f"\n[FAILURE] RepoAgent internal error: {exc}")
        return 1

    _print_final_report(final_state, issue)
    return 0 if final_state.get("test_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
