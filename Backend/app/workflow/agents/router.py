"""
workflow/agents/router.py
=========================
Query Router — the very first node in the LangGraph graph.

Classifies every incoming query into one of three execution paths
BEFORE any planning or retrieval begins:

  DEEP_PATH   Complex legal tasks that need the full multi-agent pipeline.
              → Requires the Planner agent to decompose into steps.
              Examples: "Draft a legal notice for illegal termination",
                        "Compare gratuity under old vs new code",
                        "My employer fired me without notice, what are my rights
                         and how much am I owed?"

  FAST_QA     Single-hop factual questions answerable from one Qdrant search.
              → Skips the Planner, goes directly to the Retriever agent.
              Examples: "What is the PF contribution rate?",
                        "How many days of earned leave per year under Factories Act?",
                        "What is the penalty under Section 14B of the EPF Act?"

  CHITCHAT    Greetings, capability questions, out-of-scope queries.
              → Routes to the lightweight Conversational agent (no DB search).
              Examples: "Hello", "What can you do?", "What is the weather today?"

Classification logic (three layers, fast-to-slow):
  Layer 1: Keyword fast-path (instant, no LLM call)
           — catches obvious CHITCHAT and obvious FAST_QA
  Layer 2: LLM structured classification (only when Layer 1 is uncertain)
           — uses a tiny Ollama call with a tight prompt + JSON output

LangGraph contract:
  Input  : GraphState (reads raw_query, resolved_query, entity_memory)
  Output : partial GraphState dict
           - sets query_path: "DEEP_PATH" | "FAST_QA" | "CHITCHAT"
           - sets fast_qa_target_act (for FAST_QA: which act to search)
           - appends router thought to messages[]

graph_builder.py reads query_path via path_router() conditional edge
to send the state to: planner_node | retriever_node | convo_node
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.workflow.state import GraphState, ChatMessage

logger = logging.getLogger(__name__)

# ===========================================================================
# Act objectives — loaded once for FAST_QA act targeting
# ===========================================================================

_ACT_OBJ_PATH = Path(__file__).parent.parent / "data" / "act_objectives.json"
_ACT_OBJECTIVES: dict = {}


def _load_acts() -> dict:
    global _ACT_OBJECTIVES
    if _ACT_OBJECTIVES:
        return _ACT_OBJECTIVES
    if _ACT_OBJ_PATH.exists():
        with open(_ACT_OBJ_PATH, "r", encoding="utf-8") as f:
            _ACT_OBJECTIVES = json.load(f)
        logger.info("[Router] Loaded %d acts from act_objectives.json", len(_ACT_OBJECTIVES))
    else:
        logger.warning("[Router] act_objectives.json not found — act targeting disabled")
    return _ACT_OBJECTIVES


# Trigger index for fast act matching: word → [act_name, ...]
_TRIGGER_INDEX: dict[str, list[str]] = {}


def _build_trigger_index() -> None:
    for act_name, data in _load_acts().items():
        for word in data.get("trigger_words", []):
            _TRIGGER_INDEX.setdefault(word.lower(), []).append(act_name)


_build_trigger_index()


def _keyword_act_match(query: str) -> list[str]:
    """Return act names matched by trigger keywords in the query."""
    q_lower = query.lower()
    matched: set[str] = set()
    for word, acts in _TRIGGER_INDEX.items():
        if word in q_lower:
            matched.update(acts)
    return list(matched)


# ===========================================================================
# Layer 1 — keyword fast-path classification
# ===========================================================================

# CHITCHAT signals — if any present AND no legal signal → CHITCHAT
_CHITCHAT_PATTERNS = [
    r"\b(hello|hi|hey|good\s*(morning|afternoon|evening))\b",
    r"\bhow\s+are\s+you\b",
    r"\bwhat\s+(can|do)\s+you\s+do\b",
    r"\bwho\s+are\s+you\b",
    r"\bthank(s| you)\b",
    r"\bbye\b",
    r"\bweather\b",
    r"\bjoke\b",
]
_CHITCHAT_RE = re.compile("|".join(_CHITCHAT_PATTERNS), re.IGNORECASE)

# Legal signals — presence of any of these means NOT chitchat
_LEGAL_SIGNALS = re.compile(
    r"\b(act|section|rule|labour|labor|employer|employee|salary|wages|pf|epf|esi|"
    r"gratuity|termination|retrenchment|notice|court|legal|rights|penalty|"
    r"provident|maternity|strike|union|compliance|form|register|dues|overtime|"
    r"dismiss|fired|laid.off|compensation|tribunal|discharge|contract)\b",
    re.IGNORECASE,
)

# FAST_QA signals — definition/fact queries with no complex situation
_FAST_QA_PATTERNS = [
    r"^what\s+is\s+(the\s+)?(rate|amount|limit|period|definition|penalty|fine|"
    r"minimum|maximum|calculation|formula)\b",
    r"^how\s+many\s+(days|months|weeks|hours)\b",
    r"^what\s+(does|is)\s+section\s+\d+",
    r"^define\s+\b",
    r"^explain\s+(what|the\s+meaning|the\s+definition)\b",
    r"^what\s+is\s+pf\b",
    r"^what\s+is\s+esi\b",
    r"^what\s+is\s+gratuity\b",
]
_FAST_QA_RE = re.compile("|".join(_FAST_QA_PATTERNS), re.IGNORECASE)

# DEEP_PATH signals — complex multi-step situations
_DEEP_SIGNALS = re.compile(
    r"\b(draft|write|generate|create|notice|letter|complain|sued|fired me|"
    r"terminated me|without notice|illegal|wrongful|calculate.*owed|how much.*owed|"
    r"compare|difference.*between|old.*law.*new|new.*code|draft.*form|"
    r"am\s+i\s+entitled|what\s+are\s+my\s+rights|can\s+(he|they|employer)\b|"
    r"is\s+this\s+legal|what\s+should\s+i\s+do)\b",
    re.IGNORECASE,
)


def _layer1_classify(query: str) -> str | None:
    """
    Fast keyword classification. Returns path string or None if uncertain.
    None means Layer 2 (LLM) must decide.
    """
    q = query.strip()

    # No legal signal at all + chitchat pattern → CHITCHAT
    has_legal  = bool(_LEGAL_SIGNALS.search(q))
    has_chat   = bool(_CHITCHAT_RE.search(q))

    if has_chat and not has_legal:
        return "CHITCHAT"

    # Clear DEEP_PATH signal
    if _DEEP_SIGNALS.search(q):
        return "DEEP_PATH"

    # Short definitive fact question (no situation described)
    if _FAST_QA_RE.search(q) and len(q.split()) < 20:
        return "FAST_QA"

    # Query with a named entity situation (employer + action) → DEEP
    if has_legal and len(q.split()) > 25:
        return "DEEP_PATH"

    return None  # uncertain — ask LLM


# ===========================================================================
# Layer 2 — LLM classification (only when Layer 1 is uncertain)
# ===========================================================================

_ROUTER_SYSTEM_PROMPT = """
You are the Query Router for an Indian Labour Law AI assistant.
Classify the user query into EXACTLY ONE of three paths.

PATHS:
  DEEP_PATH  — Multi-step legal tasks. Use when:
               • User describes a situation involving employer/employee conflict
               • Query needs drafting (notice, letter, form)
               • Query needs comparing old vs new law
               • Query needs calculation of dues (gratuity, PF arrears, notice pay)
               • Query asks "what are my rights" or "is this legal" about a specific incident
               • Query contains complex facts (dates, amounts, multiple acts involved)

  FAST_QA    — Single-hop factual lookup. Use when:
               • User asks for a rate, limit, definition, or penalty amount
               • Query is about one specific section or provision
               • No dispute or personal situation is described
               • Can be answered from a single statutory clause
               Examples: "What is the PF contribution rate?"
                         "How many days of notice under IDA?"
                         "What is Section 25F?"

  CHITCHAT   — Use when:
               • Greeting, thanks, or small talk
               • Asking about AI capabilities ("what can you do?")
               • Completely out of scope (weather, sports, etc.)

OUTPUT: Valid JSON only — no markdown, no explanation.
{"path": "DEEP_PATH"} or {"path": "FAST_QA"} or {"path": "CHITCHAT"}
""".strip()

_llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0,
    format="json",
)


async def _layer2_classify(query: str) -> str:
    """LLM-based classification. Returns path string."""
    try:
        response = await _llm.ainvoke([
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"QUERY: {query}\n\nClassify:"),
        ])
        raw = response.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        path = parsed.get("path", "DEEP_PATH")
        if path not in ("DEEP_PATH", "FAST_QA", "CHITCHAT"):
            logger.warning("[Router] LLM returned unknown path %r → defaulting to DEEP_PATH", path)
            path = "DEEP_PATH"
        return path
    except Exception as e:
        logger.warning("[Router] LLM classification failed (%s) → defaulting to DEEP_PATH", e)
        return "DEEP_PATH"


# ===========================================================================
# Act targeting for FAST_QA
# ===========================================================================

async def _identify_target_act(query: str) -> str | None:
    """
    For FAST_QA: identify which specific act to search in labor_DB.
    Uses trigger keywords first, then LLM if ambiguous.
    Returns exact act name from act_objectives.json, or None.
    """
    matched = _keyword_act_match(query)
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        # Multiple matches — ask LLM to pick the single most relevant
        acts = _load_acts()
        acts_block = "\n".join(
            f'"{name}": {acts[name]["objective"][:80]}'
            for name in matched if name in acts
        )
        try:
            response = await _llm.ainvoke([
                SystemMessage(content=(
                    "You are selecting the single most relevant Indian Labour Act for a query.\n"
                    "Output ONLY valid JSON: {\"act\": \"<exact act name>\"}"
                )),
                HumanMessage(content=(
                    f"QUERY: {query}\n\n"
                    f"CANDIDATE ACTS:\n{acts_block}\n\n"
                    "Pick ONE act name verbatim:"
                )),
            ])
            raw    = response.content.strip().removeprefix("```json").removesuffix("```").strip()
            parsed = json.loads(raw)
            return parsed.get("act")
        except Exception:
            return matched[0]  # fallback to first match
    return None   # no match → retriever will do full-collection search


# ===========================================================================
# LangGraph node
# ===========================================================================

async def router_node(state: GraphState) -> dict[str, Any]:
    """
    LangGraph entry node — classifies the query and sets query_path.

    Writes to GraphState:
      query_path          : "DEEP_PATH" | "FAST_QA" | "CHITCHAT"
      fast_qa_target_act  : str | None  (only relevant for FAST_QA)
    """
    raw_query     = state.get("resolved_query") or state["raw_query"]
    messages      = list(state.get("messages", []))

    # Layer 1: fast keyword check
    path = _layer1_classify(raw_query)
    layer = 1

    # Layer 2: LLM if uncertain
    if path is None:
        path  = await _layer2_classify(raw_query)
        layer = 2

    logger.info("[Router] Query classified as %s (Layer %d)", path, layer)

    # For FAST_QA: identify target act to focus Qdrant search
    target_act = None
    if path == "FAST_QA":
        target_act = await _identify_target_act(raw_query)
        logger.info("[Router] FAST_QA target act: %s", target_act or "(full collection)")

    # Build router thought message
    path_labels = {
        "DEEP_PATH": "Complex legal task → Planner will decompose into steps",
        "FAST_QA":   f"Single-hop fact query → Retriever will search directly"
                     + (f" in [{target_act}]" if target_act else " (all acts)"),
        "CHITCHAT":  "Conversational query → no DB search needed",
    }

    thought: ChatMessage = {
        "role":        "agent_thought",
        "content":     f"Path: {path}\n{path_labels[path]}",
        "agent_label": "Router",
    }

    plan_steps = []
    if path == "FAST_QA":
        plan_steps = [{
            "step_id": 0,
            "description": f"Find the factual answer for: {raw_query}",
            "tool_hint": "retrieve",
            "collection_hint": "laborDB", 
            "status": "pending",
            "result_summary": None
        }]

    return {
        "query_path":         path,
        "fast_qa_target_act": target_act,
        "messages":           messages + [thought],
        # Only inject the dummy plan if FAST_QA. Otherwise, leave it alone for the Planner.
        **({"plan_steps": plan_steps, "current_step_index": 0} if path == "FAST_QA" else {})
    }

# ===========================================================================
# Conditional edge function — used by graph_builder.py
# ===========================================================================

def path_router(state: GraphState) -> str:
    """
    Reads query_path and returns the next node name for LangGraph edges.
    Called after router_node completes.
    """
    path = state.get("query_path", "DEEP_PATH")
    mapping = {
        "DEEP_PATH": "planner",
        "FAST_QA":   "retriever",
        "CHITCHAT":  "convo",
    }
    return mapping.get(path, "planner")