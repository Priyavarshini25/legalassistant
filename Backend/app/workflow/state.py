"""
workflow/state.py
=================
The "Case File" — the single TypedDict flowing through every LangGraph node.

Upgrades in this version:
  - PlanStep gets collection_hint so Step Definer knows which Qdrant DB to search
  - RRFConfig TypedDict for tunable hybrid search parameters (from env)
  - ChatMessage gets "thinking" role (planner stream) and timestamp
  - GraphState gets rrf_config, compliance_notes, form_template fields
  - EntityMemory gets notice_period_days (extracted by new spaCy layer)
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Sub-types
# ---------------------------------------------------------------------------
class CaseJudgement(TypedDict):
    case_name: str
    year: Optional[str]
    court: str
    court_tier: str
    bench_size: Optional[int]
    citation: Optional[str]
    source_url: Optional[str]
    topic: Optional[str]
    importance_score: Optional[int]
    legal_issue: Optional[str]
    facts_summary: Optional[str]
    principle_laid_down: Optional[str]
    relevant_sections: list[str]
    new_code_mapping: Optional[str]
    keywords: list[str]
    overruled_status: Optional[str]
    rrf_score: Optional[float]


class ComplianceChunk(TypedDict):
    chunk_type: str             # "amendment_rule" | "form_template"
    jurisdiction: Optional[str]
    legal_status: Optional[str]
    act_name: list[str]
    keywords: list[str]
    description: Optional[str]
    # amendment_rule fields
    section: Optional[str]
    text: Optional[str]
    replaced_old_forms: list[str]
    new_forms_applicable: list[str]
    # form_template fields
    form_name: Optional[str]
    form_title: Optional[str]
    purpose: Optional[str]
    markdown_preview: Optional[str]
    jinja_template_reference: Optional[str]
    rrf_score: Optional[float]


class FormTemplate(TypedDict):
    reference_id: str
    parent_act: str
    act: str
    document_type: str           # "Form" | "Rule"
    jinja_template: str
    required_fields: list[dict]  # [{var_name, prompt_user}]
    linked_rules: list[str]
    linked_forms: list[str]
    description: str
    keywords: list[str]
    jurisdiction: Optional[str]


class ComplianceNote(TypedDict):
    chunk_id: str
    code_name: str
    relevant_section: str
    provision_title: str
    provision_text: str
    new_or_revision_text: Optional[str]
    change_nature: str
    key_obligations: list[str]
    target_stakeholders: list[str]
    is_new_provision: bool
    rrf_score: Optional[float]

class PlanStep(TypedDict):
    step_id:          int
    description:      str
    tool_hint:        Literal["retrieve", "compliance", "Compare","draft", "clarify", "synthesise"]
    status:           Literal["pending", "in_progress", "complete", "failed"]
    result_summary:   Optional[str]
    # New in this upgrade:
    agent:            str           # "retriever"|"drafting"|"compliance"|"comparator"|"synthesiser"
    target_acts:      list          # exact act names from act_objectives.json (validated)
    collection:       Optional[str] # "laborDB"|"forms"|"central_rules"|"compliance"|"comparator_labor"
    needs_case_law:   bool          # True → retriever cascades to labor_judgments
    case_law_intent:  Optional[str] # describes what bare-act vs judgment comparison to make
 


class RRFConfig(TypedDict):
    """Tunable RRF hybrid search parameters — read from env vars."""
    dense_top_k:     int    # candidates from dense vector
    sparse_top_k:    int    # candidates from sparse vector
    rrf_k:           int    # RRF constant (default 60)
    alpha:           float  # dense weight in score blend (0–1)
    score_threshold: float  # minimum RRF score to keep


class EntityMemory(TypedDict):
    
    user_name:              Optional[str]
    employer_name:          Optional[str]
    user_role:              Optional[str]
    date_of_joining:        Optional[str]
    date_of_termination:    Optional[str]
    monthly_basic_salary:   Optional[float]
    monthly_da:             Optional[float]
    pf_months_unpaid:       Optional[int]
    notice_period_days:     Optional[int]   # NEW — extracted by spaCy layer
    state_of_employment:    Optional[str]
    establishment_name:     Optional[str]
    sub_domain:             Optional[str]   # e.g. "Workplace Safety", "Wages"
    any_other:              dict[str, Any]


class EvidenceChunk(TypedDict):
    """Compressed legal note produced by the Extractor Agent."""
    act_name:        str
    section_number:  str
    clause_text:     str
    relevance_score: float
    source_chunk_id: str    # Qdrant point ID for Reviewer audit trail


class ChatMessage(TypedDict):
    """A single message in the conversation + agent thought stream."""
    role:        Literal["user", "assistant", "system", "agent_thought", "thinking"]
    content:     str
    agent_label: Optional[str]   # "Planner", "Retriever", "Reviewer" etc.
    timestamp:   Optional[str]   # ISO string, set by chat_router on persist


# ---------------------------------------------------------------------------
# Master GraphState
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    """
    The case file threaded through every LangGraph node.
    Agents APPEND to lists; they never overwrite earlier values.
    LangGraph's AsyncPostgresSaver checkpoints this after every node.
    """

    # ── Session ───────────────────────────────────────────────────────────
    session_id:  str
    user_id:     Optional[str]

    # ── Module 2: Cognitive Intake ────────────────────────────────────────
    raw_query:      str           # Exactly what the user typed
    resolved_query: str           # After 3-layer coreference resolution
    entity_memory:  EntityMemory  # Persisted across turns, populated by NER

    # ── Module 2: Planner output ──────────────────────────────────────────
    plan_steps:           list[PlanStep]   # Ordered to-do list (all shown to UI before execution)
    current_step_index:   int              # Pointer into plan_steps
    rrf_config:           RRFConfig        # Hybrid search tuning params

    # ── Module 3: Research loop ───────────────────────────────────────────
    evidence:           list[EvidenceChunk]   # Compressed legal clauses
    retrieval_attempts: int                   # CRAG retry counter
    last_search_query:  Optional[str]         # For CRAG re-query loop

    # ── Module 4: Execution results ───────────────────────────────────────
    calculated_dues:      dict[str, Any]   # {"gratuity": 45000, "pf_arrears": 18000}
    compliance_notes:     list[str]        # Checklist items from compliance agent
    clarification_needed: list[str]        # Missing slots the Clarifier must ask
    form_template:        Optional[str]    # Active form reference_id being slot-filled
    form_fields_collected: dict[str, Any]  # Collected slot values so far
    draft_html:           Optional[str]    # Jinja2-rendered notice/form text
    draft_pdf_path:       Optional[str]    # Absolute path on disk

    # ── Module 5: Synthesis & review ──────────────────────────────────────
    draft_response:   Optional[str]   # NEW: Hidden draft for the Reviewer to audit
    final_response:   Optional[str]   # Approved conversational answer (Visible to UI)
    reviewer_critique: Optional[str]  # Non-null means reviewer rejected draft
    review_attempts:  int             # Max 2 review cycles

    # ── UI streaming ──────────────────────────────────────────────────────
    messages:    list[ChatMessage]   # Full turn history + agent thoughts
    is_complete: bool
    error:       Optional[str]
    draft_pass_count: int   # tracks slot-fill loop passes (max 3)
