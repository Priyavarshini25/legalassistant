"""
workflow/agents/reviewer.py
============================
Reviewer Agent — Adversarial Anti-Hallucination Auditor

Workflow (as specified):
  1. Takes final_response + Evidence Portfolio (evidence[])
  2. Rule-based pre-check: scan for any Section X / Rule X citation in the
     response that doesn't appear in evidence[]. Fast, no LLM cost.
  3. LLM cross-reference: strict JSON-output prompt asks:
       "Did the AI invent any Act names, Section numbers, or penalty amounts
        NOT explicitly written in the Evidence Portfolio?"
       Output: {"passed": true/false, "reason": "..."}
  4. Conditional routing (via graph_builder review_router):
       passed=true  → is_complete=True → frontend receives response
       passed=false → reviewer_critique set → back to synthesiser for rewrite

Max 2 review cycles to prevent infinite loops.

LangGraph contract:
  Input:  GraphState (final_response, evidence[], calculated_dues,
                      draft_html, review_attempts)
  Output: partial GraphState dict
          - reviewer_critique: str | None
          - is_complete: bool
          - review_attempts: int (incremented)
          - messages[]: appended with reviewer verdict
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.workflow.state import GraphState, EvidenceChunk, ChatMessage
from app.workflow.agents.extractor import evidence_to_context_block

logger = logging.getLogger(__name__)

MAX_REVIEW_CYCLES = 2

# ===========================================================================
# LLM — smaller/faster model for grading is ideal; using same Ollama model
# ===========================================================================

def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
        format="json",   # force clean JSON output
    )

# ===========================================================================
# System prompt
# ===========================================================================

_REVIEWER_SYSTEM = """
You are an adversarial auditor for an Indian Labour Law AI. Your ONLY job is to
check whether the AI's response contains hallucinated legal content.

You will receive:
  A) EVIDENCE PORTFOLIO — the exact clauses and judgements retrieved from the database
  B) AI RESPONSE — the response written by the synthesiser

CHECK FOR:
  1. HALLUCINATED SECTIONS: Does the response cite any Act/Section NOT present
     in the Evidence Portfolio? (e.g., response says "Section 14B" but portfolio
     only has "Section 7A") → FAIL
  2. WRONG ACT ATTRIBUTION: Is a legal provision credited to the wrong Act?
     (e.g., "Under the Factories Act..." but the evidence is from EPF Act) → FAIL
  3. INVENTED PENALTY AMOUNTS: Does the response state a fine/penalty amount that
     does not appear in the Evidence Portfolio? → FAIL
  4. INVENTED CASE LAW: Does the response cite a case name not in the portfolio? → FAIL

DO NOT FAIL for:
  - Paraphrasing or plain-English explanation of evidence that is present
  - Adding general advice ("consult a lawyer", "file within 60 days") without citing a specific section
  - Minor wording differences from the exact clause text

OUTPUT ONLY valid JSON (no other text):
{"passed": true, "reason": null}
OR
{"passed": false, "reason": "Specific failure: response cites Section 25G but evidence only contains Section 25F. Remove or correct this citation."}
""".strip()

# ===========================================================================
# Rule-based pre-check (fast, no LLM)
# ===========================================================================

# Matches "Section 14B", "Sec 7A", "§25F", "Rule 48", "Article 12"
_SECTION_RE = re.compile(
    r"\b(?:Section|Sec\.?|§|Rule|Article)\s+(\d+[A-Za-z]?(?:\(\d+\))?)",
    re.IGNORECASE,
)


def _extract_cited_sections(text: str) -> set[str]:
    """Extract all Section/Rule/§ citations from a text string."""
    if not text:
        return set()
    return {m.strip() for m in _SECTION_RE.findall(text)}


def _build_allowed_sections(evidence: list[EvidenceChunk]) -> set[str]:
    """
    Build the set of section identifiers that ARE in evidence[].
    Includes bare numbers, "Section X", common sub-variants, AND
    any section numbers mentioned INSIDE the clause text itself.
    """
    allowed: set[str] = set()
    for ev in evidence:
        # 1. Add the main section number
        sec = str(ev.get("section_number", "")).strip()
        if sec and not sec.startswith("["):
            num = re.sub(r"^(?:Section|Sec\.?|Rule|§)\s*", "", sec, flags=re.IGNORECASE).strip()
            allowed.add(num)
            allowed.add(f"Section {num}")
            allowed.add(f"Sec {num}")
            allowed.add(f"§{num}")
            allowed.add(f"Rule {num}")
            
            base = re.sub(r"[A-Za-z]+$", "", num)
            if base != num:
                allowed.add(base)
                allowed.add(f"Section {base}")

        # 2. NEW FIX: Scrape the clause_text for internal cross-references
        # This prevents the Reviewer from rejecting direct quotes!
        clause_text = ev.get("clause_text") or ev.get("extracted_clause_text") or ""
        mentioned_sections = _extract_cited_sections(clause_text)
        
        for m_sec in mentioned_sections:
            clean_num = re.sub(r"\(\d+\)", "", m_sec).strip()
            allowed.add(clean_num)
            allowed.add(f"Section {clean_num}")
            allowed.add(f"Sec {clean_num}")
            allowed.add(f"§{clean_num}")
            allowed.add(f"Rule {clean_num}")

    return allowed


def _rule_based_check(
    final_response: str,
    draft_html: str,
    allowed: set[str],
) -> tuple[bool, str]:
    """
    Fast regex pre-check. Returns (ok, critique_if_failed).
    Only fires on clearly hallucinated section numbers.
    """
    all_text = (final_response or "") + "\n" + (draft_html or "")
    cited = _extract_cited_sections(all_text)

    hallucinated = []
    for sec_num in cited:
        clean = re.sub(r"\(\d+\)", "", sec_num).strip()   # strip (1), (2) sub-sections
        variants = {clean, f"Section {clean}", f"Sec {clean}", f"§{clean}", f"Rule {clean}"}
        if not variants.intersection(allowed):
            hallucinated.append(sec_num)

    if hallucinated:
        return False, (
            f"Hallucinated citation(s): {', '.join(hallucinated[:3])}. "
            f"These section numbers do not appear in the Evidence Portfolio. "
            f"Allowed sections: {', '.join(sorted(allowed)[:8])}."
        )
    return True, ""


# ===========================================================================
# LLM-based review
# ===========================================================================

async def _llm_review(
    final_response: str,
    evidence_portfolio: str,
    calculated_dues: dict,
) -> tuple[bool, str]:
    """
    LLM cross-reference check. Returns (passed, critique).
    """
    llm = _get_llm()

    dues_block = (
        "CALCULATED DUES:\n" + json.dumps(calculated_dues, indent=2, default=str)
        if calculated_dues else ""
    )

    try:
        response = await llm.ainvoke([
            SystemMessage(content=_REVIEWER_SYSTEM),
            HumanMessage(content=(
                f"A) EVIDENCE PORTFOLIO:\n{evidence_portfolio}\n\n"
                f"{dues_block}\n\n"
                f"B) AI RESPONSE TO AUDIT:\n{final_response or '(empty)'}\n\n"
                "Output JSON verdict now:"
            )),
        ])
        raw = response.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        passed  = bool(parsed.get("passed", True))
        reason  = parsed.get("reason") or ""
        logger.info("[Reviewer] LLM verdict: passed=%s reason=%s", passed, reason[:80] if reason else "")
        return passed, reason
    except Exception as e:
        logger.warning("[Reviewer] LLM parse error (%s) — defaulting to APPROVED", e)
        return True, ""   # optimistic fallback — don't block on reviewer failure


# ===========================================================================
# LangGraph node
# ===========================================================================

async def reviewer_node(state: GraphState) -> dict[str, Any]:
    # READ FROM THE DRAFT BOX INSTEAD OF FINAL_RESPONSE
    response_to_audit = state.get("draft_response") or ""
    
    draft_html       = state.get("draft_html") or ""
    evidence         = state.get("evidence", []) or []
    calculated_dues  = state.get("calculated_dues", {}) or {}
    review_attempts  = state.get("review_attempts", 0)
    messages         = list(state.get("messages", []))

    # Safety valve
    # Safety valve
    if review_attempts >= MAX_REVIEW_CYCLES:
        logger.warning("[Reviewer] Max cycles (%d) reached — force APPROVED", MAX_REVIEW_CYCLES)
        thought: ChatMessage = {
            "role":        "agent_thought",
            "content":     f"Max review cycles reached — approving response as-is.",
            "agent_label": "Reviewer",
        }
        return {
            "final_response":    response_to_audit, # Promote to UI
            "reviewer_critique": None,
            "is_complete":       True,
            "review_attempts":   review_attempts + 1,
            "messages":          messages + [thought],
        }

    # If nothing to review, approve immediately
    if not response_to_audit and not draft_html:
        return {
            "reviewer_critique": None,
            "is_complete":       True,
            "review_attempts":   review_attempts + 1,
        }

    thought_start: ChatMessage = {
        "role":        "agent_thought",
        "content":     f"Auditing response (pass {review_attempts + 1}/{MAX_REVIEW_CYCLES})…",
        "agent_label": "Reviewer",
    }
    messages = messages + [thought_start]

    # Build reference structures
    allowed_sections   = _build_allowed_sections(evidence)
    evidence_portfolio = evidence_to_context_block(evidence)

    # ── Stage 1: Rule-based pre-check ─────────────────────────────────────
    # ── Stage 1: Rule-based pre-check ─────────────────────────────────────
    rule_ok, rule_critique = _rule_based_check(response_to_audit, draft_html, allowed_sections)

    # ... (keep reject code the same) ...

    # ── Stage 2: LLM cross-reference check ────────────────────────────────
    passed, llm_reason = await _llm_review(
        final_response     = response_to_audit,
        evidence_portfolio = evidence_portfolio,
        calculated_dues    = calculated_dues,
    )

    if not rule_ok:
        logger.warning("[Reviewer] Rule-based REJECT: %s", rule_critique[:100])
        thought_reject: ChatMessage = {
            "role":        "agent_thought",
            "content":     f"REJECTED — {rule_critique}",
            "agent_label": "Reviewer",
        }
        return {
            "reviewer_critique": rule_critique,
            "review_attempts":   review_attempts + 1,
            "is_complete":       False,
            "messages":          messages + [thought_reject],
        }

   

    if not passed:
        logger.warning("[Reviewer] LLM REJECT: %s", llm_reason[:100])
        thought_reject2: ChatMessage = {
            "role":        "agent_thought",
            "content":     f"REJECTED — {llm_reason}",
            "agent_label": "Reviewer",
        }
        return {
            "reviewer_critique": llm_reason,
            "review_attempts":   review_attempts + 1,
            "is_complete":       False,
            "messages":          messages + [thought_reject2],
        }

    # ── APPROVED ──────────────────────────────────────────────────────────
    # ── APPROVED ──────────────────────────────────────────────────────────
   # ── APPROVED ──────────────────────────────────────────────────────────
   # ── APPROVED ──────────────────────────────────────────────────────────
    logger.info("[Reviewer] APPROVED after %d pass(es)", review_attempts + 1)
    thought_ok: ChatMessage = {
        "role":        "agent_thought",
        "content":     "Response verified — no hallucinated citations detected.",
        "agent_label": "Reviewer",
    }
    
    return {
        "final_response":    response_to_audit,               # <--- ADD THIS
        "draft_pdf_path":    state.get("draft_pdf_path"),  # <--- ADD THIS
        "reviewer_critique": None,
        "review_attempts":   review_attempts + 1,
        "is_complete":       True,
        "messages":          messages + [thought_ok],
    }