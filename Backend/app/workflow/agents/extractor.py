"""
workflow/agents/extractor.py
============================
Module 3 — Extractor Agent (Context Compression)

Fixes applied vs original
--------------------------
FIX 1 — Duplicate extract_evidence definition (dead code replaced the live one)
  Python silently replaced the first definition with the second at import time.
  First definition deleted. Single authoritative definition with full routing
  (form_template / amendment_rule / case_judgment / comparator / bare_act) kept.

FIX 2 — ev.get() on TypedDict raises AttributeError
  evidence_to_context_block and get_cited_sections called ev.get('act_name')
  on an EvidenceChunk TypedDict. Replaced with direct key access + try/except
  for graceful fallback on malformed chunks.

FIX 3 — _extract_from_amendment_rule act_name list/str handling
  chunk.get("act_name") can return a str OR a list[str] depending on the DB
  record. The original blindly did acts[0] which raises TypeError on a string.
  Added normalisation: if str use directly; if list take first element.

FIX 4 — import re was mid-file (after get_cited_sections)
  Moved to top-level imports to avoid implicit load-order dependency.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import settings
from app.workflow.state import EvidenceChunk
from app.workflow.prompts.system_prompts import EXTRACTOR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


# ===========================================================================
# LLM
# ===========================================================================

def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.OLLAMA_MODEL,
        temperature=0,
        base_url=settings.OLLAMA_BASE_URL,
    )


# ===========================================================================
# Per-source extraction helpers
# ===========================================================================

async def _extract_from_bare_act(
    chunk: dict,
    step_description: str,
    llm: ChatOllama,
) -> list[EvidenceChunk]:
    """LLM clause extraction for bare act sections. Falls back to summary."""
    act_name    = chunk.get("act_name", "")
    section_num = chunk.get("section_number", "")
    full_text   = chunk.get("text", "")
    summary     = chunk.get("plain_english_summary", "")
    source_id   = f"{act_name}__S{section_num}"
    score       = float(chunk.get("_score", 0.0))

    messages = [
        SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"PLAN STEP: {step_description}\n\n"
            f"ACT: {act_name}\n"
            f"SECTION: {section_num}\n"
            f"SECTION TITLE: {chunk.get('section_title', '')}\n"
            f"CLAUSE TYPE: {chunk.get('clause_type', '')}\n\n"
            f"FULL TEXT:\n{full_text}\n\n"
            "Output ONLY valid JSON as specified in your instructions."
        )),
    ]

    try:
        response = await llm.ainvoke(messages)
        raw = response.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)

        results: list[EvidenceChunk] = []
        for clause in parsed.get("extracted_clauses", []):
            clause_text = clause.get("clause_text", "").strip()
            if not clause_text:
                continue
            results.append(EvidenceChunk(
                act_name        = act_name,
                section_number  = clause.get("section_number", section_num),
                clause_text     = clause_text,
                relevance_score = score,
                source_chunk_id = source_id,
            ))

        if results:
            logger.info("[Extractor] bare_act §%s → %d clause(s)", section_num, len(results))
            return results

    except Exception as exc:
        logger.warning("[Extractor] LLM parse error §%s: %s — fallback", section_num, exc)

    fallback_text = summary or full_text[:400]
    return [EvidenceChunk(
        act_name        = act_name,
        section_number  = section_num,
        clause_text     = fallback_text,
        relevance_score = score,
        source_chunk_id = source_id,
    )]


def _extract_from_case_judgment(chunk: dict) -> EvidenceChunk:
    """Structured extraction for case judgments — no LLM needed."""
    case_name  = chunk.get("case_name", "")
    year       = str(chunk.get("year", ""))
    citation   = chunk.get("citation", "")
    court_tier = chunk.get("court_tier", chunk.get("court", ""))
    issue      = chunk.get("legal_issue", "")[:300]
    principle  = chunk.get("principle_laid_down", "")[:500]
    source_url = chunk.get("source_url", "")
    new_map    = chunk.get("new_code_mapping", "")

    clause_text = (
        f"Case: {case_name} ({year}) | {court_tier}\n"
        f"Citation: {citation}\n"
        f"Legal Issue: {issue}\n"
        f"Principle: {principle}"
    )
    if new_map:
        clause_text += f"\nNew Code Mapping: {new_map}"
    if source_url:
        clause_text += f"\nSource: {source_url}"

    return EvidenceChunk(
        act_name        = court_tier,
        section_number  = f"[{citation}]",
        clause_text     = clause_text,
        relevance_score = float(chunk.get("_score", 0.0)),
        source_chunk_id = citation or case_name,
    )


def _extract_from_comparator(chunk: dict) -> EvidenceChunk:
    """Structured extraction for comparator chunks — no LLM needed."""
    rtd       = chunk.get("raw_text_data") or {}
    tags      = chunk.get("llm_enriched_tags") or {}
    code_name = chunk.get("_code_name") or chunk.get("document_context", {}).get("code_name", "")
    section   = rtd.get("relevant_section", "")
    title     = rtd.get("provision_title", "")[:200]
    old_text  = rtd.get("provision_text", "")[:400]
    new_text  = rtd.get("new_or_revision_text", "")[:400]
    impact    = rtd.get("impacted_parties_text", "")[:200]
    change    = tags.get("change_nature") or chunk.get("_change_nature", "")
    is_new    = (
        tags.get("is_new_provision")
        if tags.get("is_new_provision") is not None
        else chunk.get("_is_new", False)
    )

    clause_text = (
        f"Code: {code_name} | Section: {section}\n"
        f"Provision: {title}\n"
        f"Change type: {change} | New provision: {is_new}\n"
        f"Current text: {old_text}\n"
        f"What changed: {new_text}\n"
        f"Impact: {impact}"
    )

    return EvidenceChunk(
        act_name        = code_name,
        section_number  = section,
        clause_text     = clause_text,
        relevance_score = float(chunk.get("_score", 0.0)),
        source_chunk_id = chunk.get("chunk_id", f"{code_name}_{section}"),
    )


def _extract_from_form_template(chunk: dict) -> EvidenceChunk:
    """
    Handles form chunks from the Drafting and Compliance agents.
    Scrapes Section/Rule references so the Reviewer can whitelist them.
    """
    form_name = chunk.get("reference_id") or chunk.get("form_name", "Unknown Form")
    act_name  = chunk.get("act") or chunk.get("parent_act", "Applicable Labour Act")
    purpose   = chunk.get("description") or chunk.get("purpose", "")

    combined          = f"{purpose} {chunk.get('raw_text', '')}"
    mentioned_sections = re.findall(
        r'\b(?:Section|Rule)\s*\d+[A-Z]?\b', combined, re.IGNORECASE
    )

    clause_text = (
        f"Document: {form_name}. "
        f"Purpose: {purpose}. "
        f"Mentioned rules: {', '.join(mentioned_sections) or 'none'}"
    )

    return EvidenceChunk(
        act_name        = act_name,
        section_number  = form_name,
        clause_text     = clause_text,
        relevance_score = float(chunk.get("_score", 1.0)),
        source_chunk_id = form_name,
    )


def _extract_from_amendment_rule(chunk: dict) -> EvidenceChunk:
    """
    Handles compliance rule / penalty chunks.

    FIX 3: act_name can be str OR list[str] depending on the DB record.
    Normalised so acts[0] never raises TypeError.
    """
    raw_act = chunk.get("act_name", "Ease of Compliance Rules")
    if isinstance(raw_act, list):
        act_name = raw_act[0] if raw_act else "Ease of Compliance Rules"
    else:
        act_name = str(raw_act) if raw_act else "Ease of Compliance Rules"

    section = chunk.get("section", "General Rule")
    clause_text = (
        f"Rule/Section: {section}\n"
        f"Requirement: {chunk.get('description', '')}\n"
        f"Exact Text: {chunk.get('text', '')[:500]}"
    )

    return EvidenceChunk(
        act_name        = act_name,
        section_number  = section,
        clause_text     = clause_text,
        relevance_score = float(chunk.get("_score", 1.0)),
        source_chunk_id = section,
    )


# ===========================================================================
# Main extractor function — called by retriever.py
# FIX 1: single definition only. The original had two; Python ran only the
# second. The dead first definition has been deleted.
# ===========================================================================

async def extract_evidence(
    step_description: str,
    verified_chunks: list[dict],
) -> list[EvidenceChunk]:
    """
    Public entry point called by retriever.py after CRAG grading.

    Routing priority:
      1. doc_type=="Form"  or chunk_type=="form_template" → form extractor
      2. chunk_type=="amendment_rule" or doc_type=="Rule" → amendment extractor
      3. _source=="case_judgment"                         → case extractor
      4. _source=="comparator"                            → comparator extractor
      5. default                                          → bare_act LLM extractor
    """
    if not verified_chunks:
        return []

    llm      = _get_llm()
    evidence: list[EvidenceChunk] = []

    for chunk in verified_chunks:
        source     = chunk.get("_source", "bare_act")
        chunk_type = chunk.get("chunk_type", "")
        doc_type   = chunk.get("document_type", "")

        try:
            if doc_type == "Form" or chunk_type == "form_template":
                ev = _extract_from_form_template(chunk)
                evidence.append(ev)
                logger.debug(
                    "[Extractor] form_template: %s",
                    chunk.get("form_name") or chunk.get("reference_id", "")[:50],
                )

            elif chunk_type == "amendment_rule" or doc_type == "Rule":
                ev = _extract_from_amendment_rule(chunk)
                evidence.append(ev)
                logger.debug("[Extractor] amendment_rule §%s", chunk.get("section", "")[:50])

            elif source == "case_judgment":
                ev = _extract_from_case_judgment(chunk)
                evidence.append(ev)
                logger.debug("[Extractor] case_judgment: %s", chunk.get("case_name", "")[:50])

            elif source == "comparator":
                ev = _extract_from_comparator(chunk)
                evidence.append(ev)
                logger.debug("[Extractor] comparator: %s", chunk.get("_code_name", "")[:50])

            else:
                clauses = await _extract_from_bare_act(chunk, step_description, llm)
                evidence.extend(clauses)

        except Exception as exc:
            logger.error(
                "[Extractor] Failed (source=%s, chunk_type=%s, doc_type=%s): %s",
                source, chunk_type, doc_type, exc,
            )

    logger.info(
        "[Extractor] %d EvidenceChunks from %d verified chunks",
        len(evidence), len(verified_chunks),
    )
    return evidence


# ===========================================================================
# Format helpers — used by synthesiser and reviewer
# ===========================================================================

def evidence_to_context_block(evidence: list[EvidenceChunk]) -> str:
    """
    Formats EvidenceChunk list into a prompt-ready context block.

    FIX 2: original called ev.get('act_name') on a TypedDict → AttributeError.
    Replaced with direct key access + try/except for graceful degradation.
    """
    if not evidence:
        return "No evidence retrieved."

    lines: list[str] = []
    for ev in evidence:
        try:
            act  = ev["act_name"]       or "Unknown Act"
            sec  = ev["section_number"] or "Unknown Section"
            text = ev["clause_text"]    or "No text available."
        except (KeyError, TypeError):
            # Malformed chunk (e.g. plain dict missing keys) — degrade gracefully
            act  = ev.get("act_name", "Unknown Act")            # type: ignore[union-attr]
            sec  = ev.get("section_number", "Unknown Section")  # type: ignore[union-attr]
            text = (
                ev.get("clause_text")                           # type: ignore[union-attr]
                or ev.get("extracted_clause_text", "No text available.")
            )

        lines.append(f"[{act} — {sec}]")
        lines.append(text)
        lines.append("")

    return "\n".join(lines).strip()


def get_cited_sections(evidence: list[EvidenceChunk]) -> list[str]:
    """
    Deduplicated list of section identifiers for the Reviewer.
    Format: "Act Name — Section X"

    FIX 2: ev['key'] instead of ev.get('key') for TypedDict correctness.
    """
    seen:   set[str]  = set()
    result: list[str] = []

    for ev in evidence:
        try:
            key = f"{ev['act_name']} — {ev['section_number']}"
        except (KeyError, TypeError):
            key = f"{ev.get('act_name', '?')} — {ev.get('section_number', '?')}"  # type: ignore[union-attr]

        if key not in seen:
            seen.add(key)
            result.append(key)

    return result