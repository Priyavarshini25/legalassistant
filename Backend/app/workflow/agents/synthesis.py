"""
workflow/agents/synthesiser.py
================================
Synthesiser Agent — Final Response Writer

Wakes up when all plan steps are complete (current_step_index == len(plan_steps)).
Aggregates the entire GraphState into one "Evidence Portfolio" and asks the LLM
to write a structured legal consultation response.

Workflow:
  1. State Aggregation
       Pulls evidence[] (all EvidenceChunks from retriever),
       draft_html (form/notice text from drafter),
       calculated_dues{} (amounts from calculator),
       clarification_needed[] (any missing form fields).

  2. Evidence Portfolio Assembly
       Formats EvidenceChunks into a single grounded reference block:
         [Act Name — Section X]
         Exact clause text...

         [Case: XYZ vs ABC (1985) — Supreme Court]
         Principle: ...

  3. Generation
       Sends one prompt to the LLM: "Using ONLY the Evidence Portfolio, write
       a structured legal consultation response for the user's situation."

  4. State Update
       Writes final_response to GraphState.
       Graph then routes to reviewer_node for hallucination checking.

LangGraph contract:
  Input:  GraphState (evidence[], draft_html, calculated_dues{},
                      plan_steps[], entity_memory, reviewer_critique)
  Output: partial GraphState dict
          - final_response: str
          - messages[]: appended with synthesis thought
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.workflow.state import GraphState, EvidenceChunk, ChatMessage
from app.workflow.agents.extractor import evidence_to_context_block

logger = logging.getLogger(__name__)

# ===========================================================================
# LLM
# ===========================================================================

def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,   # slight temperature for natural prose
    )

# ===========================================================================
# System prompt
# ===========================================================================

_SYNTHESIS_SYSTEM = """
You are a senior Indian Labour Law consultant writing a final legal advice response.

You have been given an Evidence Portfolio — extracted statutory clauses and case
judgements retrieved from official legal databases. Your job is to synthesise
this evidence into a clear, structured response for the user.

RESPONSE STRUCTURE (use this order):
1. Brief empathetic acknowledgement (1-2 sentences about the user's situation)
2. Legal Position — what the law says about their situation
   → Cite specific Acts and Sections from the Evidence Portfolio
   → Quote the operative clause text where relevant
3. Case Law Support (only if judgements are in the portfolio)
   → Name the case, court, and year
   → State the principle laid down and how it applies here
4. Financial Entitlements (only if calculated_dues are provided)
   → State exact amounts with the formula used
5. Draft Document (only if a draft was prepared)
   → Briefly describe what was drafted and what it demands
6. Recommended Next Steps — 2-3 concrete actions the user should take
   → Filing complaints (Labour Commissioner, EPF office, etc.)
   → Time limits for filing
   → What evidence to preserve

ABSOLUTE RULES:
1. ONLY cite Acts and Sections that appear in the Evidence Portfolio below.
   NEVER use your own training knowledge to add additional sections.
2. If the Evidence Portfolio is empty for a topic, say:
   "I could not retrieve the specific provision for [topic] from the database.
    Please consult a practising advocate for this aspect."
3. If a Reviewer Critique is provided, address it directly and correct the error.
4. Write in plain English — the user is not a lawyer.
5. Be specific: name the exact act, section number, and penalty amount.
6. Length: 300-600 words. Structured but conversational.
""".strip()


# ===========================================================================
# Evidence Portfolio builder
# ===========================================================================

def _build_evidence_portfolio(
    evidence: list[EvidenceChunk],
    calculated_dues: dict,
    draft_html: str | None,
    clarification_needed: list[str],
) -> str:
    """
    Assembles all evidence sources into one reference block for the LLM.
    This is the ONLY source of truth the synthesiser may cite from.
    """
    parts = []

    # 1. Statutory clauses and case law
    if evidence:
        parts.append("=== STATUTORY CLAUSES AND CASE LAW ===")
        parts.append(evidence_to_context_block(evidence))
    else:
        parts.append("=== STATUTORY CLAUSES === (none retrieved)")

    # 2. Financial calculations
    if calculated_dues:
        parts.append("\n=== CALCULATED FINANCIAL DUES ===")
        for key, val in calculated_dues.items():
            parts.append(f"  {key}: {val}")

    # 3. Drafted document summary
    if draft_html:
        parts.append("\n=== DRAFTED DOCUMENT ===")
        # Include first 600 chars of draft as summary — full draft is in draft_html
        parts.append(draft_html[:600] + ("…" if len(draft_html) > 600 else ""))

    # 4. Missing form fields (clarification pending)
    if clarification_needed:
        parts.append("\n=== PENDING INFORMATION (form not yet complete) ===")
        parts.append(f"  Still needed: {', '.join(clarification_needed[:5])}")

    return "\n".join(parts)


def _build_context_block(memory: dict, plan_steps: list) -> str:
    """Build the user context block for the prompt."""
    lines = []
    labels = {
        "user_name":            "Employee",
        "employer_name":        "Employer",
        "user_role":            "Role",
        "date_of_joining":      "Date of joining",
        "date_of_termination":  "Date of termination",
        "monthly_basic_salary": "Salary (₹/month)",
        "pf_months_unpaid":     "Months PF unpaid",
        "state_of_employment":  "State",
    }
    for k, label in labels.items():
        v = memory.get(k)
        if v:
            lines.append(f"  {label}: {v}")

    # Include completed plan steps as context
    completed = [s for s in plan_steps if s.get("status") == "complete"]
    if completed:
        lines.append(f"\n  Research completed ({len(completed)} step(s)):")
        for step in completed:
            sr = step.get("result_summary", "")
            if sr:
                lines.append(f"    • {sr}")

    return "\n".join(lines) if lines else "  No prior context."


# ===========================================================================
# LangGraph node
# ===========================================================================

async def synthesiser_node(state: GraphState) -> dict[str, Any]:
    evidence             = state.get("evidence", []) or []
    draft_html           = state.get("draft_html")
    calculated_dues      = state.get("calculated_dues", {}) or {}
    clarification_needed = state.get("clarification_needed", []) or []
    plan_steps           = state.get("plan_steps", [])
    entity_memory        = state.get("entity_memory", {}) or {}
    raw_query            = state.get("resolved_query") or state.get("raw_query", "")
    reviewer_critique    = state.get("reviewer_critique")
    review_attempts      = state.get("review_attempts", 0)
    messages             = list(state.get("messages", []))

    # =================================================================
    # ADD THIS MISSING BYPASS GUARD HERE!
    # This prevents the Synthesiser from deleting the PDF path!
    # =================================================================
    if state.get("is_complete") and state.get("final_response"):
        thought_bypass: ChatMessage = {
            "role":        "agent_thought",
            "content":     "Bypassing synthesis — passing direct response to user.",
            "agent_label": "Synthesiser",
        }
        return {
            "final_response":    state["final_response"],
            "draft_pdf_path":    state.get("draft_pdf_path"), # <--- Carries the PDF forward!
            "reviewer_critique": None,
            "is_complete":       True, 
            "messages":          messages + [thought_bypass],
        }
    # =================================================================

    thought_start: ChatMessage = {
        "role":        "agent_thought",
        "content":     f"Synthesising final response from {len(evidence)} evidence chunk(s)…",
        "agent_label": "Synthesiser",
    }
    messages = messages + [thought_start]
    
    # ... (rest of your existing code) ...

    # ... [Rest of the existing Synthesiser code calling the LLM] ...
    llm = _get_llm()

    # Build the evidence portfolio
    portfolio = _build_evidence_portfolio(
        evidence, calculated_dues, draft_html, clarification_needed
    )
    ctx_block = _build_context_block(entity_memory, plan_steps)

    # Build critique block if reviewer rejected previous attempt
    critique_block = ""
    if reviewer_critique:
        critique_block = (
            f"\n\nREVIEWER CRITIQUE (you MUST fix this before writing the response):\n"
            f"{reviewer_critique}\n"
            f"Correct the specific error above. Do not repeat the hallucinated content."
        )
        logger.warning(
            "[Synthesiser] Rewriting after reviewer rejection (attempt %d): %s",
            review_attempts + 1, reviewer_critique[:100]
        )

    try:
        response = await llm.ainvoke([
            SystemMessage(content=_SYNTHESIS_SYSTEM),
            HumanMessage(content=(
                f"USER QUERY: {raw_query}\n\n"
                f"USER CONTEXT:\n{ctx_block}\n\n"
                f"EVIDENCE PORTFOLIO (your ONLY allowed source):\n{portfolio}"
                f"{critique_block}\n\n"
                "Write the final legal consultation response now:"
            )),
        ])
        final_response = response.content.strip()
        logger.info("[Synthesiser] Generated %d chars", len(final_response))

    except Exception as e:
        logger.error("[Synthesiser] LLM failed: %s", e)
        # Fallback: surface the evidence portfolio directly
        final_response = (
            f"I retrieved the following legal evidence for your query:\n\n{portfolio}\n\n"
            f"Please consult a practising advocate to interpret this for your specific situation."
        )

    thought_done: ChatMessage = {
        "role":        "agent_thought",
        "content":     "Final response written — sending to Reviewer for verification.",
        "agent_label": "Synthesiser",
    }
    messages = messages + [thought_done]

    return {
        "draft_response":  final_response, # Saves to the hidden draft box!
        "reviewer_critique": None,   
        "is_complete": False,        
        "messages":        messages,
    }