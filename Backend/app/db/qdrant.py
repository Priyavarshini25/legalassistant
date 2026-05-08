

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from typing import Any, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue,
    MatchAny, SparseVector, Prefetch, FusionQuery, Fusion
)

from app.workflow.state import (
    EvidenceChunk, CaseJudgement, ComplianceChunk,
    FormTemplate, ComplianceNote, RRFConfig,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Collection registry
# ---------------------------------------------------------------------------

QDRANT_CLUSTER_URL = "https://fe1fd6fc-890b-437d-9452-928ac9e6a255.us-east4-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY     = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.5IKrFXvEkshVT9VzI6B5HygBblurjq6zhk_Aof5Vau4"

COLL_LABOR_DB       = "labor_DB"
COLL_JUDGEMENTS     = "labor_judgments"
COLL_CENTRAL_RULES  = "central_rules2"
COLL_COMPLIANCE     = "compliance_labor"
COLL_COMPARATOR     = "comparator_labour_codes"

# vector_name → (dense_vec_name, sparse_vec_name | None)
# vector_name → ([list_of_dense_vecs], sparse_vec_name | None)
_VEC_CONFIG: dict[str, tuple[list[str], Optional[str]]] = {
    COLL_LABOR_DB:      (["query_vec", "legal_text_vec"], None),
    COLL_JUDGEMENTS:    ([""],                            None),
    COLL_CENTRAL_RULES: (["dense"],                       "sparse"),
    COLL_COMPLIANCE:    (["dense"],                       "sparse"),
    COLL_COMPARATOR:    (["dense_search_content"],        "sparse"),
}


# ---------------------------------------------------------------------------
# Singleton client
# ---------------------------------------------------------------------------

_client: Optional[AsyncQdrantClient] = None

def get_qdrant_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        _client = AsyncQdrantClient(
            url=QDRANT_CLUSTER_URL,
            api_key=QDRANT_API_KEY,
            timeout=30,
            prefer_grpc=False,
        )
        logger.info("[Qdrant] Client ready → %s", QDRANT_CLUSTER_URL)
    return _client


# ---------------------------------------------------------------------------
# Embed function — injected from main.py at startup
# ---------------------------------------------------------------------------

_embed_fn = None

def set_embed_fn(fn):
    """Register the sentence-transformers embed callable."""
    global _embed_fn
    _embed_fn = fn

async def _embed(text: str) -> list[float]:
    if _embed_fn is None:
        raise RuntimeError("Embed function not set. Call db.qdrant.set_embed_fn() in main.py")
    loop = asyncio.get_event_loop()
    # Run blocking SentenceTransformer in thread pool
    return await loop.run_in_executor(None, _embed_fn, text)


# ---------------------------------------------------------------------------
# Sparse vector builder (BM25-style TF; replace with SPLADE for production)
# ---------------------------------------------------------------------------

def _sparse_vec(text: str) -> SparseVector:
    """
    TF-normalised sparse vector from token hashes.
    Replace _embed_fn's sparse counterpart with a proper SPLADE/BM42 model
    (e.g. prithivida/Splade_PP_en_v1) for better sparse recall.
    """
    tokens = text.lower().split()
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])
    freq: dict[int, float] = {}
    for tok in tokens:
        idx = int(hashlib.sha256(tok.encode()).hexdigest(), 16) % 50_000
        freq[idx] = freq.get(idx, 0.0) + 1.0
    total = sum(freq.values())
    return SparseVector(
        indices=list(freq.keys()),
        values=[v / total for v in freq.values()],
    )


# ---------------------------------------------------------------------------
# Core RRF search
# ---------------------------------------------------------------------------

async def rrf_search(
    collection: str,
    query_text: str,
    config: RRFConfig,
    metadata_filter: Optional[Filter] = None,
    use_legal_text_vec: bool = False,   # Safe to leave in signature so you don't break retriever.py
) -> list[dict[str, Any]]:
    """
    Native Qdrant Server-Side Reciprocal Rank Fusion hybrid search.
    Handles Dense+Sparse, Dense+Dense, and Single-Vector gracefully.
    """
    client = get_qdrant_client()
    
    # Grab the list of dense vectors and the optional sparse vector
    dense_names, sparse_name = _VEC_CONFIG.get(collection, (["dense"], None))

    query_vector = await _embed(query_text)

    # ── 1. Build Prefetch Queries ─────────────────────────────────────────
    prefetch_requests = []
    
    # Create a prefetch for EVERY dense vector assigned to this collection
    for d_name in dense_names:
        prefetch_requests.append(
            Prefetch(
                query=query_vector,
                using=d_name,
                limit=config["dense_top_k"],
                filter=metadata_filter,
            )
        )

    # Add sparse prefetch if the collection supports it
    if sparse_name:
        try:
            prefetch_requests.append(
                Prefetch(
                    query=_sparse_vec(query_text),
                    using=sparse_name,
                    limit=config["sparse_top_k"],
                    filter=metadata_filter,
                )
            )
        except Exception as exc:
            logger.debug("[Qdrant] Sparse search skipped for %s: %s", collection, exc)

    # ── 2. Execute Search (Fusion vs Standard) ────────────────────────────
    if len(prefetch_requests) > 1:
        # Multiple vectors configured (Dense+Dense OR Dense+Sparse) -> Perform Native RRF
        response = await client.query_points(
            collection_name=collection,
            prefetch=prefetch_requests,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=max(config["dense_top_k"], config["sparse_top_k"]), 
            with_payload=True,
        )
    else:
        # Single vector configured (e.g., labor_judgements) -> Standard Search
        response = await client.query_points(
            collection_name=collection,
            query=query_vector,
            using=dense_names[0], # Use the single dense vector
            limit=config["dense_top_k"],
            query_filter=metadata_filter,
            with_payload=True,
            score_threshold=0.0,
        )

    # ── 3. Format Results ─────────────────────────────────────────────────
    return [
        {**r.payload, "_rrf_score": r.score, "_point_id": r.id}
        for r in response.points
        if r.score >= config["score_threshold"]
    ]
# ---------------------------------------------------------------------------
# Payload converters
# ---------------------------------------------------------------------------

def to_evidence_chunk(p: dict, collection: str) -> EvidenceChunk:
    return EvidenceChunk(
        act_name=p.get("act_name"),
        section_number=p.get("section_number"),
        section_title=p.get("section_title"),
        chapter=p.get("chapter"),
        clause_type=p.get("clause_type"),
        actionable_intent=p.get("actionable_intent"),
        plain_english_summary=p.get("plain_english_summary"),
        sub_domain=p.get("sub_domain"),
        extracted_clause_text=p.get("text") or p.get("raw_text") or "",
        schedule_link=p.get("schedule_link"),
        rule_reference_id=p.get("reference_id"),
        parent_act=p.get("parent_act"),
        keywords=p.get("keywords") or [],
        collection=collection,
        qdrant_point_id=str(p.get("_point_id", "")),
        rrf_score=p.get("_rrf_score"),
    )


def to_case_judgement(p: dict) -> CaseJudgement:
    full = p.get("full_json") or {}
    return CaseJudgement(
        case_name=p.get("case_name") or full.get("case_name", ""),
        year=p.get("year") or full.get("year"),
        court=p.get("court") or full.get("court", ""),
        court_tier=p.get("court_tier") or full.get("court_tier", ""),
        bench_size=p.get("bench_size") or full.get("bench_size"),
        citation=p.get("citation") or full.get("citation"),
        source_url=p.get("source_url") or full.get("source_url"),
        topic=p.get("topic"),
        importance_score=p.get("importance_score") or full.get("importance_score"),
        legal_issue=p.get("legal_issue") or full.get("legal_issue"),
        facts_summary=p.get("facts_summary") or full.get("facts_summary"),
        principle_laid_down=p.get("principle_laid_down") or full.get("principle_laid_down"),
        relevant_sections=p.get("relevant_sections") or full.get("relevant_sections") or [],
        new_code_mapping=p.get("new_code_mapping") or full.get("new_code_mapping"),
        keywords=p.get("keywords") or full.get("keywords") or [],
        overruled_status=p.get("overruled_status") or full.get("overruled_status"),
        rrf_score=p.get("_rrf_score"),
    )


def to_compliance_chunk(p: dict) -> ComplianceChunk:
    return ComplianceChunk(
        chunk_type=p.get("chunk_type", ""),
        jurisdiction=p.get("jurisdiction"),
        legal_status=p.get("legal_status"),
        act_name=p.get("act_name") or [],
        keywords=p.get("keywords") or [],
        description=p.get("description"),
        section=p.get("section"),
        text=p.get("text"),
        replaced_old_forms=p.get("replaced_old_forms") or [],
        new_forms_applicable=p.get("new_forms_applicable") or [],
        form_name=p.get("form_name"),
        form_title=p.get("form_title"),
        purpose=p.get("purpose"),
        markdown_preview=p.get("markdown_preview"),
        jinja_template_reference=p.get("jinja_template_reference"),
        rrf_score=p.get("_rrf_score"),
    )


def to_form_template(p: dict) -> FormTemplate:
    return FormTemplate(
        reference_id=p.get("reference_id", ""),
        parent_act=p.get("parent_act", ""),
        act=p.get("act", ""),
        document_type=p.get("document_type", "Form"),
        jinja_template=p.get("jinja_template", ""),
        required_fields=p.get("required_fields") or [],
        linked_rules=p.get("linked_rules") or [],
        linked_forms=p.get("linked_forms") or [],
        description=p.get("description", ""),
        keywords=p.get("keywords") or [],
        jurisdiction=p.get("jurisdiction"),
    )


def to_compliance_note(p: dict) -> ComplianceNote:
    raw = p.get("raw_text_data") or {}
    enriched = p.get("llm_enriched_tags") or {}
    return ComplianceNote(
        chunk_id=p.get("chunk_id", ""),
        code_name=p.get("_code_name") or (p.get("document_context") or {}).get("code_name", ""),
        relevant_section=p.get("_relevant_section") or raw.get("relevant_section", ""),
        provision_title=raw.get("provision_title", ""),
        provision_text=raw.get("provision_text") or p.get("dense_search_content", ""),
        new_or_revision_text=raw.get("new_or_revision_text"),
        change_nature=p.get("_change_nature") or enriched.get("change_nature", ""),
        key_obligations=enriched.get("key_obligations") or [],
        target_stakeholders=p.get("_stakeholders") or enriched.get("target_stakeholders") or [],
        is_new_provision=p.get("_is_new") or enriched.get("is_new_provision", False),
        rrf_score=p.get("_rrf_score"),
    )


# ---------------------------------------------------------------------------
# Filter builders
# ---------------------------------------------------------------------------

def filter_sub_domain(sub_domain: str) -> Filter:
    return Filter(must=[FieldCondition(key="sub_domain", match=MatchValue(value=sub_domain))])

def filter_clause_type(clause_type: str) -> Filter:
    return Filter(must=[FieldCondition(key="clause_type", match=MatchValue(value=clause_type))])

def filter_act_name(act_name: str) -> Filter:
    return Filter(must=[FieldCondition(key="act_name", match=MatchValue(value=act_name))])

def filter_chunk_type(chunk_type: str) -> Filter:
    return Filter(must=[FieldCondition(key="chunk_type", match=MatchValue(value=chunk_type))])

def filter_keywords(kw_list: list[str]) -> Filter:
    return Filter(must=[FieldCondition(key="keywords", match=MatchAny(any=kw_list))])

def filter_importance(min_score: int = 5) -> Filter:
    """Only fetch high-importance judgements."""
    from qdrant_client.models import Range
    return Filter(must=[FieldCondition(key="importance_score", range=Range(gte=min_score))])