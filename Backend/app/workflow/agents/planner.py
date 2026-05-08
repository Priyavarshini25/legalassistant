"""
workflow/agents/planner.py
==========================
Module 2 — Strategic Planning Agent

Fixes applied vs original
--------------------------
FIX 1 — Comparator stub / wrong graph routing  (Smoking Gun 1)
  tool_hint for "comparator" was hardcoded to "retrieve", making the graph
  router dispatch the step to the retriever node (stub) instead of comparator_node.
  Changed to "compare" so the LangGraph conditional edge routes correctly.
  Added _COMPARATOR_TRIGGER_RE prefilter + routing hint injected into the human
  turn so the LLM consistently assigns agent="comparator" even for queries that
  don't use the literal word "compare" (e.g. "key provisions between X and Y").

FIX 2 — Over-strict filter_hints causing zero Qdrant results  (Smoking Gun 2)
  The previous version auto-generated change_nature and require_numerical hints
  from keywords. A query about "calculation of PF" produced
  change_nature="Numerical_Change" but the actual chunk had
  _change_nature="Definition_Change", so Qdrant excluded it entirely.
  Fix: change_nature and require_numerical are NEVER auto-generated.
  Only stakeholder hints (additive MatchAny — never excludes) are auto-detected.
  change_nature / require_numerical can only come from the LLM's own JSON output
  when it has high explicit confidence.

FIX 3 — filter_hints field missing from PlanStep / _parse_plan
  _parse_plan now reads, validates, and propagates the filter_hints field.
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

from app.workflow.state import GraphState, PlanStep, ChatMessage

logger = logging.getLogger(__name__)


# ===========================================================================
# act_objectives.json — loaded once at import time
# ===========================================================================

_ACT_OBJ_PATH    = Path(__file__).parent.parent / "data" / "act_objectives.json"
_ACT_OBJECTIVES: dict      = {}
_VALID_ACT_NAMES: set[str] = set()


def _load_acts() -> dict:
    global _ACT_OBJECTIVES, _VALID_ACT_NAMES
    if _ACT_OBJECTIVES:
        return _ACT_OBJECTIVES
    if _ACT_OBJ_PATH.exists():
        with open(_ACT_OBJ_PATH, "r", encoding="utf-8") as f:
            _ACT_OBJECTIVES = json.load(f)
        _VALID_ACT_NAMES = set(_ACT_OBJECTIVES.keys())
        logger.info("[Planner] Loaded %d acts from act_objectives.json", len(_ACT_OBJECTIVES))
    else:
        logger.warning("[Planner] act_objectives.json not found at %s", _ACT_OBJ_PATH)
    return _ACT_OBJECTIVES


_TRIGGER_INDEX: dict[str, list[str]] = {}


def _build_trigger_index() -> None:
    for act_name, data in _load_acts().items():
        for word in data.get("trigger_words", []):
            _TRIGGER_INDEX.setdefault(word.lower(), []).append(act_name)


_build_trigger_index()


def _keyword_acts(query: str) -> list[str]:
    q = query.lower()
    matched: set[str] = set()
    for word, acts in _TRIGGER_INDEX.items():
        if word in q:
            matched.update(acts)
    return list(matched)


# ===========================================================================
# FIX 1 — Comparator intent prefilter
# ===========================================================================

_COMPARATOR_TRIGGER_RE = re.compile(
    r"""
    \b(
        compar(?:e|ed|es|ing|ison)
        | vs\.?
        | versus
        | chang(?:e|ed|es|ing)
        | revis(?:e|ed|es|ion)
        | differ(?:ence|ent|s)
        | new\s+(?:code|law|provision|act)
        | old\s+(?:act|law|provision)
        | equivalent\s+to
        | moved?\s+to
        | where\s+(?:is|has|was)
        | what\s+(?:is\s+the\s+)?new
        | new\s+obligation
        | definition\s+chang
        | section\s+mapping
        | repeal(?:ed|s)?
        | transitional
        | savings?\s+clause
        | under\s+the\s+new
        | before\s+and\s+after
        | erstwhile
        | new\s+labour\s+code
        | four\s+(?:labour\s+)?codes
        | consolidat(?:ed|ion)
        | key\s+provisions?\s+between
        | provisions?\s+between
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _query_needs_comparator(query: str) -> bool:
    return bool(_COMPARATOR_TRIGGER_RE.search(query))


# ===========================================================================
# FIX 2 — Safe stakeholder-only hint detection
# change_nature / require_numerical deliberately NOT auto-detected here.
# ===========================================================================

_STAKEHOLDER_MAP: dict[str, list[str]] = {
    "payroll":         ["Payroll"],
    "hr":              ["HR"],
    "human resource":  ["HR"],
    "compliance":      ["Compliance"],
    "finance":         ["Finance"],
    "employer":        ["HR", "Compliance"],
    "employee":        ["HR"],
    "accountant":      ["Finance", "Payroll"],
}


def _detect_stakeholder_hints(query: str) -> dict:
    """
    Returns {stakeholders: [...]} only when an explicit role keyword is found.
    Never sets change_nature or require_numerical (see FIX 2).
    """
    q_lower = query.lower()
    matched: list[str] = []
    for keyword, roles in _STAKEHOLDER_MAP.items():
        if keyword in q_lower:
            for role in roles:
                if role not in matched:
                    matched.append(role)
    return {"stakeholders": matched} if matched else {}


# ===========================================================================
# LLM instances
# ===========================================================================

_llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0,
    format="json",
)

_llm_text = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0,
)


# ===========================================================================
# System prompt builder
# ===========================================================================

def _build_system_prompt(candidate_acts: list[str]) -> str:
    acts      = _load_acts()
    show_acts = candidate_acts if candidate_acts else list(acts.keys())

    acts_block = "\n".join(
        f'  "{name}":\n'
        f'    purpose: {acts[name]["objective"][:120]}\n'
        f'    keywords: {", ".join(acts[name].get("trigger_words", [])[:8])}'
        for name in show_acts
        if name in acts
    )

    return f"""You are the Strategic Planning Agent for an Indian Labour Law AI.
Your ONLY job: decompose the user's legal query into a minimal ordered plan.
Each step MUST specify which sub-agent and which act(s) to use.

AVAILABLE ACTS AND THEIR PURPOSE (use EXACT names):
{acts_block}

SUB-AGENTS AND THEIR COLLECTIONS:
  "retriever"   → searches labor_DB (bare acts) + optionally labor_judgments (case law)
                  Use for: single-act rights, penalties, entitlements.
                  DO NOT use for old vs new law comparisons.
  "drafting"    → searches Labor_central_rules (forms + procedural rules)
                  Use for: filling official forms, generating legal notices.
  "compliance"  → searches Ease_Of_Compliance_2017
                  Use for: compliance checklists, statutory registers.
  "comparator"  → searches comparator_labour_codes + repeal.json + section_mapping.json
                  MUST BE USED for ANY query involving:
                    "compare", "comparison", "vs", "versus"
                    "changed", "changes", "how has X changed"
                    "difference", "different between"
                    "new code", "new act", "new law", "new provision"
                    "old act", "old law", "erstwhile act"
                    "equivalent to", "moved to", "where has X been moved"
                    "definition changed", "new obligation", "revised"
                    "repealed", "savings clause", "transitional"
                    "section mapping", "before and after"
                    "key provisions between X and Y"
                    "under the new labour code"

COLLECTION VALUES (for each step's "collection" field):
  "laborDB"          → bare act sections, penalties, rights
  "forms"            → official statutory forms
  "central_rules"    → procedural rules
  "compliance"       → compliance registers, checklists
  "comparator_labor" → old vs new act comparisons

CASE LAW RULES (for "needs_case_law" field):
  Set true ONLY when: employer action legality dispute, wrongful termination,
  what courts decided, contested situation (not a clear statutory fact).
  Set false for: penalty amounts, definitions, form-filling, calculations,
  section mapping, all comparison queries.

CASE LAW INTENT (when needs_case_law=true):
  "Compare what Section 25F IDA says vs what courts held about notice pay"

FILTER HINTS (for "filter_hints" field — comparator steps only):
  Set stakeholders ONLY when user explicitly names a professional role:
    "payroll officer"       → {{"stakeholders": ["Payroll"]}}
    "HR and compliance"     → {{"stakeholders": ["HR", "Compliance"]}}
    "finance department"    → {{"stakeholders": ["Finance"]}}
  For ALL other queries including general comparisons, section mappings,
  repeal queries, "how has X changed" queries — use filter_hints={{}}.
  NEVER guess change_nature. NEVER set require_numerical unless user
  explicitly asks only for headcount or wage thresholds.

OUTPUT FORMAT — valid JSON array ONLY, no markdown:
[
  {{
    "description":     "One clear sentence describing this step",
    "agent":           "retriever" | "drafting" | "compliance" | "comparator",
    "target_acts":     ["Exact Act Name 1", "Exact Act Name 2"],
    "collection":      "laborDB" | "forms" | "central_rules" | "compliance" | "comparator_labor",
    "needs_case_law":  true | false,
    "case_law_intent": "..." | null,
    "filter_hints":    {{}}
  }},
  ...
  {{
    "description":  "Synthesise a clear plain-English explanation",
    "agent":        "synthesiser",
    "target_acts":  [],
    "collection":   null,
    "needs_case_law": false,
    "case_law_intent": null,
    "filter_hints": {{}}
  }}
]

PLANNING RULES:
1. 2–5 steps maximum.
2. Use act names VERBATIM. Never invent act names.
3. Always end with exactly one "synthesise" step.
4. Money owed (PF, gratuity) → "retriever" step for formula first.
5. Legal question + drafting → "retriever" then "drafting".
6. Use "comparator" for ANY query about how a law changed, what the new code
   says vs old, section mappings, repeal, or key provisions between two acts.
   This includes "compare key provisions between X and Y". Do NOT limit this
   to queries using the exact word "compare".
7. "compliance" ONLY for registers, checklists, or audit queries.
8. filter_hints={{}} for all general queries. Only set stakeholders when an
   explicit professional role is mentioned by the user.
""".strip()


# ===========================================================================
# Coreference resolution
# ===========================================================================

_PRONOUN_RULES: list[tuple[re.Pattern, str | None, str]] = [
    (re.compile(r"\bhe\s+fired\s+me\b",           re.I), "employer_name",        "{val} terminated the Employee"),
    (re.compile(r"\bthey\s+fired\s+me\b",          re.I), "employer_name",        "{val} terminated the Employee"),
    (re.compile(r"\bhe\s+hasn['']t\s+paid\b",      re.I), "employer_name",        "{val} has not paid"),
    (re.compile(r"\bthey\s+haven['']t\s+paid\b",   re.I), "employer_name",        "{val} has not paid"),
    (re.compile(r"\bthey\s+did\s+not\s+pay\b",     re.I), "employer_name",        "{val} did not pay"),
    (re.compile(r"\bcan\s+he\b",                   re.I), "employer_name",        "can {val}"),
    (re.compile(r"\bcan\s+they\b",                 re.I), "employer_name",        "can {val}"),
    (re.compile(r"\bmy\s+employer\b",              re.I), "employer_name",        "{val}"),
    (re.compile(r"\bthe\s+company\b",              re.I), "establishment_name",   "{val}"),
    (re.compile(r"\bi\s+worked\b",                 re.I), "user_name",            "{val} worked"),
    (re.compile(r"\bmy\s+salary\b",                re.I), "monthly_basic_salary", "the salary of ₹{val}"),
]
_RESIDUAL_RE = re.compile(r"\b(he|she|they|them|his|her|their)\b", re.I)


def _resolve_coreferences(raw_query: str, memory: dict) -> str:
    result = raw_query
    for pattern, mem_key, template in _PRONOUN_RULES:
        if not pattern.search(result):
            continue
        val = memory.get(mem_key) if mem_key else ""
        if not val:
            continue
        result = pattern.sub(template.replace("{val}", str(val)), result)
    return result


async def _llm_coref(query: str, memory: dict) -> str:
    ctx  = _context_block(memory)
    resp = await _llm_text.ainvoke([
        SystemMessage(content=(
            "You are a coreference resolver for Indian Labour Law queries. "
            "Replace pronouns with the named entity from KNOWN ENTITIES. "
            "Return the rewritten query ONLY. No explanation."
        )),
        HumanMessage(content=f"KNOWN ENTITIES:\n{ctx}\n\nQUERY:\n{query}\n\nRewritten:"),
    ])
    rewritten = resp.content.strip()
    return rewritten if rewritten and len(rewritten) < len(query) * 3 else query


async def resolve_query(raw_query: str, memory: dict) -> str:
    resolved = _resolve_coreferences(raw_query, memory)
    if _RESIDUAL_RE.search(resolved) and any(
        memory.get(k) for k in ("employer_name", "user_name", "establishment_name")
    ):
        resolved = await _llm_coref(resolved, memory)
    return resolved


# ===========================================================================
# Plan parser
# ===========================================================================

_VALID_AGENTS      = {"retriever", "drafting", "compliance", "comparator", "synthesiser"}
_VALID_COLLECTIONS = {"laborDB", "forms", "central_rules", "compliance", "comparator_labor", None}


def _parse_plan(llm_output: str, valid_act_names: set[str]) -> list[PlanStep]:
    """
    FIX 1: tool_hint for "comparator" → "compare" (was "retrieve").
    FIX 3: filter_hints field read, validated, and passed through.
    """
    text = llm_output.strip()
    for fence in ("```json", "```"):
        text = text.removeprefix(fence).removesuffix(fence).strip()

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("[Planner] JSON parse failed: %s\nRaw: %s", exc, llm_output[:300])
        raise ValueError(f"Planner malformed JSON: {exc}") from exc

    if isinstance(raw, dict):
        for key in ("steps", "plan", "plan_steps"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
        else:
            raw = [raw] if "description" in raw else []

    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array, got {type(raw)}")

    # FIX 1: "compare" routes to comparator_node in the LangGraph conditional edge
    tool_hint_map = {
        "retriever":   "retrieve",
        "drafting":    "draft",
        "compliance":  "retrieve",
        "comparator":  "compare",    # ← was "retrieve" (the stub bug)
        "synthesiser": "synthesise",
    }

    steps: list[PlanStep] = []
    for i, s in enumerate(raw):
        agent = s.get("agent", "retriever")
        if agent not in _VALID_AGENTS:
            logger.warning("[Planner] Unknown agent %r → defaulting to retriever", agent)
            agent = "retriever"

        collection = s.get("collection")
        if collection not in _VALID_COLLECTIONS:
            collection = None

        raw_acts       = s.get("target_acts") or []
        validated_acts = [a for a in raw_acts if a in valid_act_names]
        if len(validated_acts) < len(raw_acts):
            dropped = set(raw_acts) - set(validated_acts)
            logger.warning("[Planner] Dropping hallucinated act names: %s", dropped)

        # FIX 3: read and validate filter_hints
        raw_hints = s.get("filter_hints") or {}
        if not isinstance(raw_hints, dict):
            raw_hints = {}
        filter_hints: dict = {}
        # stakeholders: safe additive filter
        if "stakeholders" in raw_hints and isinstance(raw_hints["stakeholders"], list):
            filter_hints["stakeholders"] = [str(x) for x in raw_hints["stakeholders"] if x]
        # change_nature / require_numerical: only accepted from LLM, never guessed
        if isinstance(raw_hints.get("change_nature"), str) and raw_hints["change_nature"]:
            filter_hints["change_nature"] = raw_hints["change_nature"]
        if raw_hints.get("require_numerical") is True:
            filter_hints["require_numerical"] = True

        steps.append(PlanStep(
            step_id         = i,
            description     = s.get("description", f"Step {i + 1}"),
            tool_hint       = tool_hint_map.get(agent, "retrieve"),
            status          = "pending",
            result_summary  = None,
            agent           = agent,
            target_acts     = validated_acts,
            collection      = collection,
            needs_case_law  = bool(s.get("needs_case_law", False)),
            case_law_intent = s.get("case_law_intent") or None,
            filter_hints    = filter_hints,
        ))

    return steps


# ===========================================================================
# LangGraph node
# ===========================================================================

async def planner_node(state: GraphState) -> dict[str, Any]:
    raw_query      = state["raw_query"]
    memory         = dict(state.get("entity_memory") or {})
    prior_messages = list(state.get("messages") or [])

    resolved_query = await resolve_query(raw_query, memory)
    logger.info("[Planner] Resolved: %r → %r", raw_query[:60], resolved_query[:60])

    thought_resolve: ChatMessage = {
        "role":        "agent_thought",
        "content":     f"Resolved query:\n`{resolved_query}`",
        "agent_label": "Planner",
    }

    # FIX 1: detect comparator intent before LLM call
    comparator_likely   = _query_needs_comparator(resolved_query)
    # FIX 2: only safe stakeholder hints (no change_nature / require_numerical)
    stakeholder_hints   = _detect_stakeholder_hints(resolved_query)
    candidate_acts      = _keyword_acts(resolved_query)

    if comparator_likely:
        logger.info("[Planner] Comparator intent detected via prefilter")

    system_prompt = _build_system_prompt(candidate_acts)
    context_block = _context_block(memory)

    hint_lines: list[str] = []
    if comparator_likely:
        hint_lines.append(
            "[ROUTING HINT] This query has comparison intent. The plan MUST use "
            "agent='comparator' and collection='comparator_labor' for the retrieval step."
        )
    if stakeholder_hints:
        hint_lines.append(
            f"[FILTER HINT] Stakeholders detected: {stakeholder_hints['stakeholders']}. "
            f"Set filter_hints={{\"stakeholders\": {stakeholder_hints['stakeholders']}}} "
            "on the comparator step only. Do not set change_nature or require_numerical."
        )
    hint_block = ("\n" + "\n".join(hint_lines)) if hint_lines else ""

    response = await _llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=(
            f"USER CONTEXT:\n{context_block}\n\n"
            f"RESOLVED QUERY:\n{resolved_query}"
            f"{hint_block}\n\n"
            "Return ONLY the JSON array of plan steps."
        )),
    ])

    valid_acts = _VALID_ACT_NAMES if _VALID_ACT_NAMES else set()
    plan_steps = _parse_plan(response.content, valid_acts)
    logger.info("[Planner] Created %d step(s)", len(plan_steps))

    agent_icons = {
        "retriever":   "⊡",
        "drafting":    "▤",
        "compliance":  "✓",
        "comparator":  "↔",
        "synthesiser": "◈",
    }
    lines = ["Action plan:"]
    for step in plan_steps:
        icon  = agent_icons.get(step.get("agent", "retriever"), "•")
        acts  = step.get("target_acts", [])
        claw  = " [+case law]" if step.get("needs_case_law") else ""
        fhint = f" [filter: {step['filter_hints']}]" if step.get("filter_hints") else ""
        atext = f" → {', '.join(acts[:2])}" if acts else ""
        lines.append(
            f"  {icon} Step {step['step_id'] + 1}: {step['description']}{atext}{claw}{fhint}"
        )

    thought_plan: ChatMessage = {
        "role":        "agent_thought",
        "content":     "\n".join(lines),
        "agent_label": "Planner",
    }

    return {
        "resolved_query":       resolved_query,
        "entity_memory":        memory,
        "plan_steps":           plan_steps,
        "current_step_index":   0,
        "retrieval_attempts":   0,
        "review_attempts":      0,
        "evidence":             [],
        "calculated_dues":      {},
        "clarification_needed": [],
        "draft_html":           None,
        "draft_pdf_path":       None,
        "final_response":       None,
        "reviewer_critique":    None,
        "is_complete":          False,
        "error":                None,
        "messages":             prior_messages + [thought_resolve, thought_plan],
    }


# ===========================================================================
# Utilities
# ===========================================================================

def _context_block(memory: dict) -> str:
    labels = {
        "user_name":            "Employee Name",
        "employer_name":        "Employer Name",
        "establishment_name":   "Establishment",
        "user_role":            "Job Role",
        "date_of_joining":      "Date of Joining",
        "date_of_termination":  "Date of Termination",
        "monthly_basic_salary": "Basic Salary (₹/month)",
        "pf_months_unpaid":     "Months PF Unpaid",
        "state_of_employment":  "State",
    }
    lines = [f"- {label}: {memory[key]}" for key, label in labels.items() if memory.get(key)]
    return "\n".join(lines) if lines else "No prior context available."