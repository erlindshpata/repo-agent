"""LangGraph assembly: node wiring + retry routing.

Flow::

    retriever -> planner -> coder -> tester -> (conditional)
                                                 |-- pass            -> END
                                                 |-- fail, retries   -> planner
                                                 |-- fail, exhausted -> END

On retry we loop back to the *planner* (not the coder) so the plan itself can
be revised using the failure logs — a failing test often means the strategy,
not just the code, was wrong.
"""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from src.agents.nodes import coder_node, planner_node, retriever_node, tester_node
from src.agents.state import GraphState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def route_after_test(state: GraphState) -> Literal["success", "retry", "fail"]:
    """Decide what to do after a test run."""
    if state.get("test_passed"):
        return "success"
    if state.get("iteration", 0) >= state.get("max_retries", 3):
        return "fail"
    return "retry"


def build_graph():
    """Build and compile the RepoAgent LangGraph."""
    graph = StateGraph(GraphState)

    graph.add_node("retriever", retriever_node)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_node)

    graph.set_entry_point("retriever")
    graph.add_edge("retriever", "planner")
    graph.add_edge("planner", "coder")
    graph.add_edge("coder", "tester")

    graph.add_conditional_edges(
        "tester",
        route_after_test,
        {"success": END, "retry": "planner", "fail": END},
    )

    return graph.compile()


def compute_final_status(state: GraphState) -> str:
    """Derive the human-facing outcome from the final state."""
    return "success" if state.get("test_passed") else "failure"
