"""
workflow/agents/retriever.py
=============================
Module 3 — Direct Research & Retrieval

Responsibilities
----------------
1. Step Definer      : rewrites the abstract plan step into a precise
                       semantic search query using the LLM.
2. RRF Hybrid Search : queries laborDB (bare acts) via dense+sparse RRF.
3. Extractor Agent   : compresses the top retrieved chunks into EvidenceChunk
                       TypedDicts — extracting only verbatim statutory text, 
                       section numbers, and clause types.
4. Judgement Filter  : optionally queries labor_judgements if the query topic
                       overlaps with known legal disputes (e.g., termination).

LangGraph contract
------------------
  Input  : GraphState (reads plan_steps[current_step_index], entity_memory,
                       evidence, case_judgements, rrf_config)
  Output : partial GraphState (writes evidence, case_judgements,
                               current_step_index, retrieval_attempts,
                               last_search_query, messages, plan_steps)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.workflow.state import (
    GraphState, EvidenceChunk, CaseJudgement,
    PlanStep, ChatMessage, RRFConfig,
)
from app.db.qdrant import (
    rrf_search, to_evidence_chunk, to_case_judgement,
    COLL_LABOR_DB, COLL_JUDGEMENTS, COLL_CENTRAL_RULES,
)
from app.workflow.prompts.system_prompts import (
    STEP_DEFINER_SYSTEM_PROMPT,
    EXTRACTOR_SYSTEM_PROMPT,
    JUDGEMENT_RELEVANCE_PROMPT,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM instances
# ---------------------------------------------------------------------------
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
# Step 1 — Step Definer
# ===========================================================================

async def _define_search_query(
    step_description: str,
    collection: str,
    entity_memory: dict,
) -> str:
    """
    Rewrites the plan step into a precise, natural language search query.
    """
    response = await _llm_text.ainvoke([
        SystemMessage(content=STEP_DEFINER_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"COLLECTION: {collection}\n"
            f"PLAN STEP: {step_description}\n"
            f"USER CONTEXT: {_memory_summary(entity_memory)}\n\n"
            "Output the search query string only. Max 30 words."
        )),
    ])
    return response.content.strip().strip('"')


# ===========================================================================
# Step 2 — RRF Search
# ===========================================================================

async def _search_collection(
    collection: str,
    query: str,
    config: RRFConfig,
    metadata_filter=None,
) -> list[dict]:
    """Run RRF search and return raw payload list."""
    results = await rrf_search(
        collection=collection,
        query_text=query,
        config=config,
        metadata_filter=metadata_filter,
    )
    logger.info("[Retriever] %s → %d results for query=%r", collection, len(results), query)
    return results


# ===========================================================================
# Step 3 — Extractor
# ===========================================================================

async def _extract_clauses(
    chunks: list[dict],
    legal_question: str,
    collection: str,
) -> list[EvidenceChunk]:
    """
    Compress raw Qdrant payloads into EvidenceChunks.
    For laborDB: asks LLM to pull only the directly relevant statutory text.
    For central_rules: converts directly (no compression needed).
    """
    if not chunks:
        return []

    if collection == COLL_CENTRAL_RULES:
        return [to_evidence_chunk(c, collection) for c in chunks]

    combined_text = "\n\n---\n\n".join(
        f"[{i+1}] act={c.get('act_name','')} §{c.get('section_number','')}\n"
        f"type={c.get('clause_type','')} | intent={c.get('actionable_intent','')}\n"
        f"text: {c.get('text','')[:1200]}"
        for i, c in enumerate(chunks)
    )

    try:
        response = await _llm.ainvoke([
            SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"LEGAL QUESTION: {legal_question}\n\n"
                f"RETRIEVED CHUNKS:\n{combined_text}\n\n"
                "Return ONLY the JSON object with extracted_clauses array."
            )),
        ])
        data = _safe_parse_json(response.content)
        clauses = data.get("extracted_clauses") or []
    except Exception as exc:
        logger.warning("[Extractor] Parse error: %s — falling back to direct convert", exc)
        return [to_evidence_chunk(c, collection) for c in chunks]

    evidence: list[EvidenceChunk] = []
    for raw_chunk, clause in zip(chunks, clauses):
        merged = {**raw_chunk}
        if clause.get("extracted_text"):
            merged["text"] = clause["extracted_text"]
        if clause.get("section_number"):
            merged["section_number"] = clause["section_number"]
        evidence.append(to_evidence_chunk(merged, collection))

    return evidence


# ===========================================================================
# Step 4 — Judgement Relevance Check
# ===========================================================================

async def _should_include_judgements(
    step_description: str,
    entity_memory: dict,
) -> bool:
    """
    Quick check: does this retrieval step warrant case law lookup?
    """
    skip_keywords = {
        "calculate", "calculation", "pf amount", "provident fund amount",
        "gratuity amount", "compliance check", "penalty amount", "fine amount",
        "register", "form", "draft notice",
    }
    include_keywords = {
        "termination", "dismissed", "retrenchment", "lockout", "strike",
        "unfair labour practice", "victimisation", "illegal",
        "wrongful", "reinstatement", "compensation",
    }
    desc_lower = step_description.lower()
    if any(kw in desc_lower for kw in skip_keywords):
        return False
    if any(kw in desc_lower for kw in include_keywords):
        return True

    try:
        response = await _llm.ainvoke([
            SystemMessage(content=JUDGEMENT_RELEVANCE_PROMPT),
            HumanMessage(content=f"STEP: {step_description}"),
        ])
        data = _safe_parse_json(response.content)
        return data.get("include_judgements", False)
    except Exception:
        return False


async def _fetch_judgements(
    query: str,
    config: RRFConfig,
    entity_memory: dict,
) -> list[CaseJudgement]:
    """Search labor_judgements collection for top case law."""
    results = await rrf_search(
        collection=COLL_JUDGEMENTS,
        query_text=query,
        config=config,
    )
    judgements = [to_case_judgement(r) for r in results[:3]]
    logger.info("[Retriever] Fetched %d case judgements", len(judgements))
    return judgements


# ===========================================================================
# Main retriever node
# ===========================================================================

async def retriever_node(state: GraphState) -> dict[str, Any]:
    """
    LangGraph node: executes one retrieve step from the plan.
    Bypasses CRAG and pipes top Hybrid Search results directly to the Extractor.
    """
    idx: int = state["current_step_index"]
    steps: list[PlanStep] = list(state["plan_steps"])
    step: PlanStep = steps[idx]
    memory: dict = state.get("entity_memory") or {}
    config: RRFConfig = state["rrf_config"]
    prior_evidence: list[EvidenceChunk] = list(state.get("evidence") or [])
    prior_judgements: list[CaseJudgement] = list(state.get("case_judgements") or [])
    prior_messages: list[ChatMessage] = state.get("messages") or []
    attempts: int = state.get("retrieval_attempts") or 0

    collection = step.get("collection_hint") or COLL_LABOR_DB
    if collection == "laborDB":
        collection = COLL_LABOR_DB
    elif collection == "Labor_central_rules":
        collection = COLL_CENTRAL_RULES

    steps[idx] = {**step, "status": "in_progress"}
    thoughts: list[ChatMessage] = []

    # 1. Define Search Query
    final_query = await _define_search_query(step["description"], collection, memory)
    
    thoughts.append(ChatMessage(
        role="thinking",
        content=f"🔍 **Retriever** searching `{collection}`\n→ `{final_query}`",
        agent_label="Retriever",
        timestamp=None,
    ))

    # 2. RRF Hybrid Search
    raw_results = await _search_collection(collection, final_query, config)
    attempts += 1
    
    # Take the top 4 chunks from the Hybrid Search to send to the Extractor
    accepted_chunks = raw_results[:4] if raw_results else []

    # 3. Extract pure legal facts
    new_evidence = await _extract_clauses(accepted_chunks, step["description"], collection)

    if new_evidence:
        thoughts.append(ChatMessage(
            role="thinking",
            content=(
                f"✅ **Extractor** filtered {len(accepted_chunks)} chunks → "
                f"{len(new_evidence)} pure evidence items\n"
                + "\n".join(
                    f"  • {e.get('act_name','?')} §{e.get('section_number','?')} — {e.get('clause_type','?')}"
                    for e in new_evidence[:4]
                )
            ),
            agent_label="Extractor",
            timestamp=None,
        ))
    else:
        thoughts.append(ChatMessage(
            role="thinking",
            content="⚠️ **Extractor** found no strictly relevant clauses in retrieved documents.",
            agent_label="Extractor",
            timestamp=None,
        ))

    # 4. Fetch Case Judgements (conditional)
    new_judgements: list[CaseJudgement] = []
    if await _should_include_judgements(step["description"], memory):
        new_judgements = await _fetch_judgements(final_query, config, memory)
        if new_judgements:
            thoughts.append(ChatMessage(
                role="thinking",
                content=(
                    f"⚖️ **Case Law** found {len(new_judgements)} relevant judgements\n"
                    + "\n".join(
                        f"  • {j['case_name']} ({j['year']}) — {j['court_tier']}"
                        for j in new_judgements
                    )
                ),
                agent_label="Retriever",
                timestamp=None,
            ))

    # 5. Update step status
    result_summary = (
        f"{len(new_evidence)} clauses from {collection}"
        + (f" + {len(new_judgements)} judgements" if new_judgements else "")
    )
    steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

    return {
        "plan_steps":          steps,
        "current_step_index":  idx + 1,
        "evidence":            prior_evidence + new_evidence,
        "case_judgements":     prior_judgements + new_judgements,
        "retrieval_attempts":  attempts,
        "last_search_query":   final_query,
        "messages":            prior_messages + thoughts,
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _memory_summary(memory: dict) -> str:
    parts = []
    for k in ("employer_name", "user_role", "sub_domain", "state_of_employment",
              "years_of_service", "pf_months_unpaid"):
        if memory.get(k):
            parts.append(f"{k}={memory[k]}")
    return ", ".join(parts) if parts else "no context"


def _safe_parse_json(text: str) -> dict:
    text = text.strip()
    for fence in ["```json", "```"]:
        text = text.removeprefix(fence).removesuffix(fence).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and parsed:
            return {"extracted_clauses": parsed}
        return {}
    except json.JSONDecodeError:
        return {}

from typing import Optional