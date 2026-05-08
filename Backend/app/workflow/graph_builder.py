
from __future__ import annotations

import json
import logging
import os
from typing import Any
from app.workflow.agents.synthesis import synthesiser_node
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from app.workflow.state import GraphState, PlanStep
from app.workflow.agents.router   import router_node, path_router
from app.workflow.agents.planner  import planner_node

logger = logging.getLogger(__name__)

# ===========================================================================
# Import real agents (replace stubs as each module is implemented)
# ===========================================================================
try:
    from app.workflow.agents.retriever  import retriever_node
except ImportError:
    retriever_node = None

try:
    from app.workflow.agents.drafting   import drafting_node
except ImportError:
    drafting_node = None

try:
    from app.workflow.agents.compliance import compliance_node
except ImportError:
    compliance_node = None

from app.workflow.agents.comparator import comparator_node

try:
    from app.workflow.agents.reviewer   import reviewer_node
except ImportError:
    reviewer_node = None


# ===========================================================================
# Stub nodes — used when real agent not yet imported
# ===========================================================================

def _make_stub(label: str, agent_label: str):
    async def stub(state: GraphState) -> dict[str, Any]:
        idx   = state["current_step_index"]
        steps = list(state["plan_steps"])
        if idx < len(steps):
            steps[idx] = {**steps[idx], "status": "complete",
                          "result_summary": f"[stub] {label} not yet implemented"}
        return {
            "plan_steps":         steps,
            "current_step_index": idx + 1,
            "messages":           list(state["messages"]) + [{
                "role": "agent_thought",
                "content": f"[Stub] {label}",
                "agent_label": agent_label,
            }],
        }
    stub.__name__ = f"{label.lower()}_stub"
    return stub


_retriever_stub  = _make_stub("Retriever",  "Retriever")
_drafting_stub   = _make_stub("Drafter",    "Drafter")
_compliance_stub = _make_stub("Compliance", "Compliance")
_comparator_stub = _make_stub("Comparator", "Comparator")


async def _reviewer_stub(state: GraphState) -> dict[str, Any]:
    return {"reviewer_critique": None, "is_complete": True}


async def _synthesiser_stub(state: GraphState) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    draft    = state.get("draft_html", "")
    summary  = (
        f"Research complete. Found {len(evidence)} verified legal clause(s).\n{draft}"
        if evidence or draft
        else "Processing complete. Full synthesis (Module 5) is being implemented."
    )
    idx   = state["current_step_index"]
    steps = list(state["plan_steps"])
    if idx < len(steps):
        steps[idx] = {**steps[idx], "status": "complete", "result_summary": "Synthesis done"}
    return {
        "plan_steps":         steps,
        "current_step_index": idx + 1,
        "final_response":     summary,
        "is_complete":        True,
        "messages":           list(state["messages"]) + [{
            "role": "agent_thought",
            "content": "Synthesis complete.",
            "agent_label": "Synthesiser",
        }],
    }


# ===========================================================================
# Lightweight conversational node (CHITCHAT path)
# ===========================================================================

_convo_llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.3,
)

_CONVO_SYSTEM = """You are LexAssist, an Indian Labour Law AI assistant.
For greetings and small talk, respond warmly and briefly.
For out-of-scope questions, explain politely that you specialise in
Indian Labour Law and offer to help with legal queries.
For capability questions, explain what you can do:
  - Answer legal questions about Indian Labour Acts
  - Draft legal notices and fill official forms
  - Check compliance obligations
  - Compare old Labour Acts with new Labour Codes 2020
Keep your response under 3 sentences."""


async def convo_node(state: GraphState) -> dict[str, Any]:
    """Handles CHITCHAT queries — no DB search, just friendly LLM response."""
    query = state.get("resolved_query") or state["raw_query"]
    try:
        resp = await _convo_llm.ainvoke([
            SystemMessage(content=_CONVO_SYSTEM),
            HumanMessage(content=query),
        ])
        answer = resp.content.strip()
    except Exception as e:
        answer = "Hello! I'm LexAssist, your Indian Labour Law assistant. How can I help you today?"

    return {
        "final_response": answer,
        "is_complete":    True,
        "messages":       list(state["messages"]) + [{
            "role":        "agent_thought",
            "content":     "Conversational response (no DB search needed).",
            "agent_label": "ConvoAgent",
        }],
    }


# ===========================================================================
# Step router — reads plan step's agent field to pick the right node
# ===========================================================================

def step_router(state: GraphState) -> str:
    """
    Routes to the correct agent for the current plan step.
    Reads both tool_hint (for compatibility) and agent field (new).
    """
    steps: list[PlanStep] = state["plan_steps"]
    idx:   int            = state["current_step_index"]

    if idx >= len(steps):
        logger.info("[StepRouter] All steps complete → synthesiser")
        return "synthesiser"

    step      = steps[idx]
    agent     = step.get("agent", "")
    tool_hint = step.get("tool_hint", "retrieve")

    # Agent field takes priority over tool_hint
    if agent in ("retriever", "drafting", "compliance", "comparator", "synthesiser"):
        mapping = {
            "retriever":   "retriever",
            "drafting":    "drafter",
            "compliance":  "compliance",
            "comparator":  "comparator",
            "synthesiser": "synthesiser",
        }
        next_node = mapping[agent]
    else:
        mapping = {
            "retrieve":   "retriever",
            "draft":      "drafter",
            "synthesise": "synthesiser",
        }
        next_node = mapping.get(tool_hint, "retriever")

    logger.info("[StepRouter] Step %d/%d agent=%s → %s", idx + 1, len(steps), agent, next_node)
    return next_node


def review_router(state: GraphState) -> str:
    if state.get("review_attempts", 0) >= 2 or state.get("is_complete"):
        return "end"
    critique = state.get("reviewer_critique")
    return "synthesiser" if critique else "reviewer"


def post_review_router(state: GraphState) -> str:
    if state.get("is_complete") or state.get("reviewer_critique") is None:
        return "end"
    if state.get("review_attempts", 0) >= 2:
        return "end"
    return "synthesiser"


# ===========================================================================
# Graph assembly
# ===========================================================================

def build_graph(checkpointer=None):
    graph = StateGraph(GraphState)

    # Resolve actual vs stub nodes
    _retriever  = retriever_node  or _retriever_stub
    _drafter    = drafting_node   or _drafting_stub
    _compliance = compliance_node or _compliance_stub
    _comparator = comparator_node or _comparator_stub
    _reviewer   = reviewer_node   or _reviewer_stub

    # Register all nodes
    graph.add_node("router",      router_node)
    graph.add_node("planner",     planner_node)
    graph.add_node("retriever",   _retriever)
    graph.add_node("drafter",     _drafter)
    graph.add_node("compliance",  _compliance)
    graph.add_node("comparator",  _comparator)
    graph.add_node("synthesiser", synthesiser_node)
    graph.add_node("reviewer",    _reviewer)
    graph.add_node("convo",       convo_node)

    # Entry: START → router
    graph.set_entry_point("router")

    # Router → planner | retriever | convo
    graph.add_conditional_edges(
        "router",
        path_router,
        {
            "planner":   "planner",
            "retriever": "retriever",
            "convo":     "convo",
        },
    )

    # Planner → step_router (DEEP_PATH multi-step execution)
    _step_edges = {
        "retriever":   "retriever",
        "drafter":     "drafter",
        "compliance":  "compliance",
        "comparator":  "comparator",
        "synthesiser": "synthesiser",
    }
    graph.add_conditional_edges("planner", step_router, _step_edges)

    # Each execution node → step_router (loops through remaining steps)
    for node in ("retriever", "drafter", "compliance", "comparator"):
        graph.add_conditional_edges(node, step_router, _step_edges)

    # Synthesiser → reviewer → end (or back for rewrite)
    # 1. Synthesiser ALWAYS goes to Reviewer (No condition needed)
    graph.add_edge("synthesiser", "reviewer")

    # 2. Define how the Reviewer routes the graph
    def post_review_router(state: GraphState):
        if state.get("is_complete"):
            return "end"
        else:
            return "synthesiser"

    # 3. Add the conditional edge for the Reviewer
    graph.add_conditional_edges(
        "reviewer",
        post_review_router,
        {
            "synthesiser": "synthesiser", 
            "end": END
        },
    )
    # CHITCHAT and FAST_QA terminal paths
    graph.add_edge("convo", END)

    return graph.compile(checkpointer=checkpointer)


compiled_graph = build_graph()