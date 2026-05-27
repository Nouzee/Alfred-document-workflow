"""LangGraph state graph builder with conditional routing.

Flow:
    EXTRACTOR → CRITIC → ALPHA_MAPPER → FINAL_ADVISOR
                   ↑            │
                   └── re-extract if critical gaps > 2
                                │
                   └── re-critic if avg alpha confidence < 0.4
"""

from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState
from .nodes import (
    alpha_mapper_node,
    critic_node,
    extractor_node,
    final_advisor_node,
)

logger = logging.getLogger(__name__)

# ── Routing limits ───────────────────────────────────────────────────────

MAX_RE_EXTRACT = 3
MAX_RE_CRITIC = 2


# ── Conditional edge functions ────────────────────────────────────────────


def _after_extractor(state: AgentState) -> str:
    """Always proceed to critic after extraction."""
    iteration = state.get("iteration_count", 0)
    return "critic" if iteration < 10 else "final_advisor"


def _after_critic(state: AgentState) -> str:
    """Route: re-extract if too many critical gaps, else proceed."""
    gaps = state.get("logical_gaps", [])
    re_extract_count = state.get("re_extract_count", 0)

    critical_count = sum(1 for g in gaps if g.get("severity") == "critical")

    if critical_count > 2 and re_extract_count < MAX_RE_EXTRACT:
        logger.info("Routing: %d critical gaps → re-extract (attempt %d/%d)",
                    critical_count, re_extract_count + 1, MAX_RE_EXTRACT)
        return "extractor"

    return "alpha_mapper"


def _after_alpha_mapper(state: AgentState) -> str:
    """Route: re-critic if average alpha confidence too low, else advise."""
    signals = state.get("alpha_signals", [])
    re_critic_count = state.get("re_critic_count", 0)

    if signals:
        avg_conf = sum(s.get("confidence", 0) for s in signals) / len(signals)
        if avg_conf < 0.4 and re_critic_count < MAX_RE_CRITIC:
            logger.info("Routing: avg alpha confidence %.2f < 0.4 → re-critic (attempt %d/%d)",
                        avg_conf, re_critic_count + 1, MAX_RE_CRITIC)
            return "critic"

    return "final_advisor"


def _increment_iteration(state: AgentState) -> dict:
    return {"iteration_count": state.get("iteration_count", 0) + 1}


def _increment_re_extract(state: AgentState) -> dict:
    return {
        "re_extract_count": state.get("re_extract_count", 0) + 1,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def _increment_re_critic(state: AgentState) -> dict:
    return {
        "re_critic_count": state.get("re_critic_count", 0) + 1,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


# ── Graph builder ────────────────────────────────────────────────────────


def build_graph() -> StateGraph:
    """Build and return a compiled LangGraph StateGraph.

    Returns a compiled graph with in-memory checkpointing for persistence
    across iterations within a session.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("extractor", extractor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("alpha_mapper", alpha_mapper_node)
    graph.add_node("final_advisor", final_advisor_node)

    # Set entry point
    graph.set_entry_point("extractor")

    # Linear edges with increment counters
    graph.add_edge("extractor", "critic")

    # Conditional edge after critic: either re-extract or → alpha_mapper
    graph.add_conditional_edges(
        "critic",
        _after_critic,
        {
            "extractor": "extractor",
            "alpha_mapper": "alpha_mapper",
        },
    )

    # Conditional edge after alpha_mapper: either re-critic or → final_advisor
    graph.add_conditional_edges(
        "alpha_mapper",
        _after_alpha_mapper,
        {
            "critic": "critic",
            "final_advisor": "final_advisor",
        },
    )

    # Terminal node
    graph.add_edge("final_advisor", END)

    # Compile with in-memory checkpointing
    memory = MemorySaver()
    compiled = graph.compile(checkpointer=memory)

    logger.info("Graph compiled with %d nodes and checkpointing", 4)
    return compiled
