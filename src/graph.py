"""LangGraph workflow and in-memory checkpointer for the agent."""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.nodes import (
    analyze_market_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    plan_search_node,
    write_brief_node,
)
from src.state import AgentState


def route_after_intake(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Route unclear intake to HITL clarification, otherwise plan the search."""
    if not state.get("is_clear") and state.get("clarifying_questions"):
        return "clarify"
    return "plan_search"


def route_after_fetch(
    state: AgentState,
) -> Literal["broaden_search", "analyze_market"]:
    """Retry low-yield searches at most twice before market analysis."""
    if (
        len(state.get("postings", [])) < 10
        and state.get("retry_count", 0) < 2
    ):
        return "broaden_search"
    return "analyze_market"


checkpointer = MemorySaver()


def build_graph():
    """Build and compile the complete Talent Market Scout workflow."""
    workflow = StateGraph(AgentState)
    workflow.add_node("intake", intake_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("plan_search", plan_search_node)
    workflow.add_node("fetch_postings", fetch_postings_node)
    workflow.add_node("broaden_search", broaden_search_node)
    workflow.add_node("analyze_market", analyze_market_node)
    workflow.add_node("write_brief", write_brief_node)

    workflow.add_edge(START, "intake")
    workflow.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    workflow.add_edge("clarify", "plan_search")
    workflow.add_edge("plan_search", "fetch_postings")
    workflow.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )
    workflow.add_edge("broaden_search", "fetch_postings")
    workflow.add_edge("analyze_market", "write_brief")
    workflow.add_edge("write_brief", END)
    return workflow.compile(checkpointer=checkpointer)


graph = build_graph()


def resume_graph(config: dict, answer: str):
    """Resume a pending clarification interrupt using LangGraph Command."""
    return graph.invoke(Command(resume=answer), config=config)
