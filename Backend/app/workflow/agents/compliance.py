"""
workflow/agents/compliance.py
==============================
Compliance Agent — Statutory Compliance Checker and Form Generator

Data sources:
  1. Qdrant: Ease_Of_Compliance_2017 collection
       Two chunk types:
         "amendment_rule"  — fields: chunk_type, act_name[], keywords[], description,
                             section, text, replaced_old_forms[], new_forms_applicable[]
         "form_template"   — fields: chunk_type, form_name, form_title, purpose,
                             markdown_preview, jinja_template_reference,
                             (may also have jinja_template inline)
       Both types: jurisdiction, legal_status

  2. compliance_rules.json (workflow/data/compliance_rules.json)
       Structured thresholds for major statutory schemes:
         applicability_employee_count_threshold
         wage_ceiling_inr / contribution rates
         filing deadlines / calculation formulas
       Used to check whether a query's employer context triggers the scheme.

Three execution modes:
  CHECKLIST       — "Am I compliant?", "What registers must I maintain?"
                    Returns structured obligations grouped by act.
  FORM_GENERATE   — "Generate Form A", "Fill the employee register", "Provide format for Form E"
                    Retrieves form_template chunk, slot-fills from entity_memory,
                    renders markdown or jinja template, generates PDF if possible.
  AMENDMENT_QUERY — "Are Form XV and Form XVI still valid?", "Which old forms does Form C replace?"
                    Retrieves amendment_rule chunks; explicitly states old→new substitutions.
  PENALTY_LOOKUP  — "What happens if I don't file on time?", "Fine for non-compliance"
                    Returns penalty amounts from amendment_rule chunks + compliance_rules.json.
  SCHEDULE_QUERY  — "What are the 5 consolidated registers under Ease of Compliance 2017?"
                    Retrieves all form_template chunks to enumerate the full schedule of forms.

LangGraph contract:
  Input:  GraphState (plan_steps[idx], entity_memory, evidence[])
  Output: partial GraphState dict
          - final_response   : formatted compliance answer
          - draft_html       : rendered form (FORM_GENERATE)
          - draft_pdf_path   : PDF path (FORM_GENERATE when WeasyPrint available)
          - is_complete      : True for FORM_GENERATE (bypasses Synthesiser)
          - plan_steps updated, current_step_index incremented
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, MatchAny,
    Prefetch, FusionQuery, Fusion,
)

from app.core.config import settings
from app.workflow.state import GraphState, EvidenceChunk, ChatMessage

logger = logging.getLogger(__name__)

# ===========================================================================
# Config
# ===========================================================================

COMPLIANCE_COLLECTION = "Ease_Of_Compliance_2017"
DENSE_VEC_NAME        = "dense_vector"
SPARSE_VEC_NAME       = "sparse_vector"
TOP_K                 = 8

_DATA_DIR              = Path(__file__).parent.parent / "data"
_COMPLIANCE_RULES_PATH = _DATA_DIR / "compliance_rules.json"
PDF_OUTPUT_DIR         = Path(os.getenv("PDF_OUTPUT_DIR", "generated_files"))
PDF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ===========================================================================
# compliance_rules.json loader
# ===========================================================================

_compliance_rules: dict | None = None


def _load_compliance_rules() -> dict:
    global _compliance_rules
    if _compliance_rules is not None:
        return _compliance_rules
    if _COMPLIANCE_RULES_PATH.exists():
        try:
            with open(_COMPLIANCE_RULES_PATH, "r", encoding="utf-8") as f:
                _compliance_rules = json.load(f)
            logger.info("[Compliance] Loaded compliance_rules.json")
        except Exception as e:
            logger.warning("[Compliance] Failed to load compliance_rules.json: %s", e)
            _compliance_rules = {}
    else:
        logger.warning("[Compliance] compliance_rules.json not found at %s", _COMPLIANCE_RULES_PATH)
        _compliance_rules = {}
    return _compliance_rules


def _get_applicable_schemes(entity_memory: dict) -> list[dict]:
    """
    Given entity_memory (employer context), return list of statutory schemes
    that apply based on employee count, salary, and other thresholds.
    Returns list of {"scheme_name", "rule", "reason_applicable"} dicts.
    """
    rules = _load_compliance_rules().get("statutory_laws", {})
    emp_count = None
    salary    = None

    # Try to extract employee count from entity_memory
    any_other = entity_memory.get("any_other") or {}
    for key in ("employee_count", "headcount", "workers", "strength"):
        val = entity_memory.get(key) or any_other.get(key)
        if val:
            try:
                emp_count = int(str(val).replace(",", "").strip())
                break
            except ValueError:
                pass

    # Try to extract salary
    salary = entity_memory.get("monthly_basic_salary")

    applicable = []
    for scheme_name, rule in rules.items():
        threshold = rule.get("applicability_employee_count_threshold")
        wage_ceil = rule.get("wage_ceiling_inr")

        reasons = []
        applies = True

        if threshold is not None and emp_count is not None:
            if emp_count < threshold:
                applies = False
            else:
                reasons.append(f"{emp_count} employees ≥ threshold of {threshold}")

        if threshold is not None and emp_count is None:
            # Unknown headcount — include with caveat
            reasons.append(f"applies if establishment has ≥ {threshold} employees")

        if wage_ceil is not None and salary is not None:
            if salary > wage_ceil:
                reasons.append(f"but employee salary ₹{salary} exceeds wage ceiling ₹{wage_ceil}")
            else:
                reasons.append(f"employee salary ₹{salary} within ceiling ₹{wage_ceil}")

        if applies:
            applicable.append({
                "scheme_name": scheme_name.replace("_", " "),
                "rule":        rule,
                "reasons":     reasons,
            })

    return applicable


def _format_scheme_checklist(scheme: dict) -> str:
    """Format a single scheme into a readable checklist block."""
    name = scheme["scheme_name"]
    rule = scheme["rule"]
    reasons = scheme.get("reasons", [])
    lines = [f"**{name}**"]
    if reasons:
        lines.append(f"  Applicability: {'; '.join(reasons)}")
    if rule.get("purpose"):
        lines.append(f"  Purpose: {rule['purpose']}")
    if rule.get("employee_contribution_percentage") is not None:
        lines.append(
            f"  Contributions: Employee {rule['employee_contribution_percentage']}% | "
            f"Employer {rule['employer_contribution_percentage']}%"
        )
    if rule.get("wage_ceiling_inr"):
        lines.append(f"  Wage ceiling: ₹{rule['wage_ceiling_inr']}")
    if rule.get("monthly_filing_deadline"):
        lines.append(f"  Filing deadline: {rule['monthly_filing_deadline']}")
    if rule.get("annual_filing_deadline"):
        lines.append(f"  Annual deadline: {rule['annual_filing_deadline']}")
    if rule.get("calculation_formula"):
        lines.append(f"  Formula: {rule['calculation_formula']}")
    if rule.get("minimum_continuous_service_years"):
        lines.append(f"  Min. service: {rule['minimum_continuous_service_years']} years")
    if rule.get("paid_leave_weeks_first_two_children"):
        lines.append(f"  Maternity leave: {rule['paid_leave_weeks_first_two_children']} weeks (first 2 children)")
    return "\n".join(lines)


# ===========================================================================
# Qdrant search
# ===========================================================================

_qdrant:  QdrantClient | None = None
_encoder = None


def _get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=settings.QDRANT_CLUSTER_URL, api_key=settings.QDRANT_API_KEY)
    return _qdrant


def _encode(text: str) -> list[float]:
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(settings.EMBED_MODEL_NAME, trust_remote_code=True)
    return _encoder.encode("search_query: " + text, normalize_embeddings=True).tolist()


def _search_compliance_db(
    query: str,
    chunk_type_filter: str | None = None,
    form_name_filter: str | None = None,
    old_form_filter: str | None = None,
) -> list[dict]:
    """
    RRF hybrid search on Ease_Of_Compliance_2017.

    chunk_type_filter: "amendment_rule" | "form_template" | None
    form_name_filter:  exact form name like "Form A", "Form E" — scroll by form_name field
    old_form_filter:   old form name like "Form XV" — scroll by replaced_old_forms field
    """
    client = _get_qdrant()

    # ── Exact form name lookup (scroll by form_name field) ────────────────
    if form_name_filter:
        variants = [
            form_name_filter,
            form_name_filter.upper(),
            form_name_filter.replace("Form ", "Form").strip(),
        ]
        try:
            points, _ = client.scroll(
                collection_name=COMPLIANCE_COLLECTION,
                scroll_filter=Filter(must=[
                    FieldCondition(key="form_name", match=MatchAny(any=variants))
                ]),
                limit=3,
                with_payload=True,
            )
            if points:
                logger.info("[Compliance] Exact form_name match '%s': %d result(s)", form_name_filter, len(points))
                return [dict(pt.payload or {}, _score=1.0, _source="compliance") for pt in points]
        except Exception as e:
            logger.warning("[Compliance] Exact form lookup failed: %s", e)

    # ── Old form name lookup (scroll by replaced_old_forms array field) ───
    if old_form_filter:
        try:
            points, _ = client.scroll(
                collection_name=COMPLIANCE_COLLECTION,
                scroll_filter=Filter(must=[
                    FieldCondition(key="replaced_old_forms", match=MatchValue(value=old_form_filter))
                ]),
                limit=5,
                with_payload=True,
            )
            if points:
                logger.info("[Compliance] replaced_old_forms match '%s': %d result(s)", old_form_filter, len(points))
                return [dict(pt.payload or {}, _score=1.0, _source="compliance") for pt in points]
        except Exception as e:
            logger.warning("[Compliance] Old form lookup failed: %s", e)

    # ── RRF hybrid search ─────────────────────────────────────────────────
    vec = _encode(query)
    qdrant_filter = None
    if chunk_type_filter:
        qdrant_filter = Filter(must=[
            FieldCondition(key="chunk_type", match=MatchValue(value=chunk_type_filter))
        ])

    try:
        results = client.query_points(
            collection_name=COMPLIANCE_COLLECTION,
            prefetch=[
                Prefetch(query=vec, using=DENSE_VEC_NAME,  filter=qdrant_filter, limit=20),
                Prefetch(query=vec, using=SPARSE_VEC_NAME, filter=qdrant_filter, limit=20),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=TOP_K,
            with_payload=True,
        ).points
        chunks = [dict(pt.payload or {}, _score=float(pt.score), _source="compliance") for pt in results]
        logger.info("[Compliance] RRF (%s): %d results", chunk_type_filter or "all", len(chunks))
        return chunks
    except Exception as e:
        logger.warning("[Compliance] RRF failed: %s — dense fallback", e)
        try:
            results = client.query_points(
                collection_name=COMPLIANCE_COLLECTION,
                query=vec, using=DENSE_VEC_NAME,
                query_filter=qdrant_filter,
                limit=TOP_K, with_payload=True,
            ).points
            return [dict(pt.payload or {}, _score=float(pt.score), _source="compliance") for pt in results]
        except Exception as e2:
            logger.error("[Compliance] All searches failed: %s", e2)
            return []


def _search_all_form_templates() -> list[dict]:
    """
    Scroll ALL form_template chunks from the collection.
    Used for SCHEDULE_QUERY (listing all 5 consolidated registers).
    """
    client = _get_qdrant()
    try:
        points, _ = client.scroll(
            collection_name=COMPLIANCE_COLLECTION,
            scroll_filter=Filter(must=[
                FieldCondition(key="chunk_type", match=MatchValue(value="form_template"))
            ]),
            limit=20,
            with_payload=True,
        )
        logger.info("[Compliance] Fetched %d form_template chunks for schedule", len(points))
        return [dict(pt.payload or {}, _score=1.0, _source="compliance") for pt in points]
    except Exception as e:
        logger.warning("[Compliance] Schedule fetch failed: %s", e)
        return []


# ===========================================================================
# Intent detection  (UPGRADED)
# ===========================================================================

# Form generation — "generate", "provide format", "blank template", "Form E" by name
_FORM_GENERATE_RE = re.compile(
    r"\b(generate|fill|create|draft|download|blank\s+template|provide\s+the\s+format|format\s+for)\b",
    re.I,
)
# Amendment / substitution queries — asks whether old forms are still valid
_AMENDMENT_RE = re.compile(
    r"\b(still\s+valid|substituted|replaced|omitted|superseded|Form\s+X{0,3}(?:IX|IV|V?I{0,3})|"
    r"old\s+form|previous\s+form|which\s+old|are\s+these\s+still|no\s+longer\s+valid)\b",
    re.I,
)
# Schedule query — asks for the full list of new consolidated forms
_SCHEDULE_RE = re.compile(
    r"\b(all\s+(?:five|5|new|consolidated)\s+(?:registers?|forms?)|"
    r"forms?\s+[A-E]\s+through\s+[A-E]|"
    r"schedule\s+(?:of\s+)?(?:registers?|forms?)|"
    r"(?:ease\s+of\s+compliance|2017)\s+(?:forms?|registers?))\b",
    re.I,
)
_PENALTY_RE = re.compile(
    r"\b(penalty|fine|imprisonment|consequence|offence|default|non.compliance)\b", re.I
)


def _detect_compliance_intent(step_description: str) -> str:
    """
    Returns one of:
      'FORM_GENERATE'   — retrieve + render a specific form template
      'AMENDMENT_QUERY' — explain old→new form substitution under 2017 rules
      'SCHEDULE_QUERY'  — list all consolidated registers (Forms A–E)
      'PENALTY_LOOKUP'  — explain penalty provisions
      'CHECKLIST'       — general compliance obligations checklist
    """
    if _SCHEDULE_RE.search(step_description):
        return "SCHEDULE_QUERY"
    if _AMENDMENT_RE.search(step_description):
        return "AMENDMENT_QUERY"
    if _FORM_GENERATE_RE.search(step_description):
        return "FORM_GENERATE"
    if _PENALTY_RE.search(step_description):
        return "PENALTY_LOOKUP"
    return "CHECKLIST"


def _extract_form_name(text: str) -> str | None:
    """Extract 'Form A', 'Form E' etc. from step description."""
    m = re.search(r"\bForm\s+([A-Z][A-Z0-9]?)\b", text, re.IGNORECASE)
    if m:
        return f"Form {m.group(1).upper()}"
    return None


def _extract_old_form_names(text: str) -> list[str]:
    """
    Extract Roman-numeral form names like 'Form XV', 'Form XVI', 'Form XXII'
    from step description (used for amendment queries).
    """
    return re.findall(r"\bForm\s+[IVXLC]+\b", text, re.IGNORECASE)


# ===========================================================================
# LLM
# ===========================================================================

def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )


# ===========================================================================
# CHECKLIST handler
# ===========================================================================

_CHECKLIST_SYSTEM = """
You are a Statutory Compliance Specialist for Indian Labour Law.
Generate a structured compliance checklist from the retrieved rules and scheme data.

FORMAT:
## Statutory Obligations for [Employer Type]

For each applicable act/scheme:
**[Act/Scheme Name]**
- Applicable if: [threshold condition]
- Key Sections: [section numbers from retrieved chunks]
- Mandatory registers/forms: [list from retrieved chunks]
- Filing deadlines: [from data]
- Penalties for non-compliance: [from amendment_rule chunks]

## Priority Actions
[Top 3 urgent compliance tasks]

## Available Forms
[List form_template chunks found — user can request generation]

RULES:
1. Use ONLY data from the retrieved chunks and scheme thresholds provided.
2. Never invent section numbers or penalty amounts not in the data.
3. If a scheme doesn't apply to the employer's context, say so clearly.
""".strip()


async def _handle_checklist(
    chunks: list[dict],
    step_desc: str,
    entity_memory: dict,
    applicable_schemes: list[dict],
) -> str:
    llm = _get_llm()

    # Format retrieved chunks
    chunk_block = []
    for c in chunks:
        ct = c.get("chunk_type", "")
        if ct == "amendment_rule":
            chunk_block.append(
                f"[Amendment Rule — Section {c.get('section','')}]\n"
                f"Acts: {', '.join(c.get('act_name', []))}\n"
                f"Description: {c.get('description','')}\n"
                f"Text: {c.get('text','')[:400]}\n"
                f"Replaced forms: {c.get('replaced_old_forms',[])} → {c.get('new_forms_applicable',[])}"
            )
        elif ct == "form_template":
            chunk_block.append(
                f"[Form Template: {c.get('form_name','')}]\n"
                f"Title: {c.get('form_title','')}\n"
                f"Purpose: {c.get('purpose','')}"
            )

    chunks_text = "\n\n".join(chunk_block) if chunk_block else "(No specific chunks retrieved)"

    # Format applicable schemes from compliance_rules.json
    scheme_text = "\n\n".join(
        _format_scheme_checklist(s) for s in applicable_schemes
    ) if applicable_schemes else "(No specific employer context — showing general obligations)"

    response = await llm.ainvoke([
        SystemMessage(content=_CHECKLIST_SYSTEM),
        HumanMessage(content=(
            f"QUERY: {step_desc}\n\n"
            f"EMPLOYER CONTEXT FROM COMPLIANCE_RULES.JSON:\n{scheme_text}\n\n"
            f"RETRIEVED COMPLIANCE RULES AND FORMS:\n{chunks_text}\n\n"
            "Generate the compliance checklist now:"
        )),
    ])
    return response.content.strip()


# ===========================================================================
# AMENDMENT_QUERY handler  (NEW)
# ===========================================================================

_AMENDMENT_SYSTEM = """
You are an Indian Labour Law compliance specialist focusing on form substitution rules.

Your task: Explain clearly which old statutory forms have been REPLACED or OMITTED
under the Ease of Compliance to Maintain Registers under various Labour Laws Rules, 2017.

FORMAT YOUR ANSWER AS:
## Form Substitution Under Ease of Compliance Rules, 2017

**Legal Basis:** [cite the rule/section number]

**Old Forms Now Omitted:**
- Form [old] → REPLACED BY → Form [new] (under [Act Name])

**New Consolidated Forms Now Applicable:**
- Form [new]: [purpose/title]

**Practical Implication:**
[1-2 sentences explaining what the employer must do now]

RULES:
1. Be explicit: state clearly that old forms are OMITTED and no longer legally valid.
2. Cite exact form names (Form XV, Form A, etc.).
3. Only use data from the retrieved chunks. Do not invent substitutions.
""".strip()


async def _handle_amendment_query(
    chunks: list[dict],
    step_desc: str,
    entity_memory: dict,
) -> str:
    """
    Handles queries like:
      - "Are Form XV and Form XVI still valid?"
      - "Which old registers does Form C replace?"
    Prioritises amendment_rule chunks.
    """
    llm = _get_llm()

    # Prioritise amendment_rule chunks, fall back to all
    amendment_chunks = [c for c in chunks if c.get("chunk_type") == "amendment_rule"]
    target_chunks    = amendment_chunks if amendment_chunks else chunks

    if not target_chunks:
        return (
            "I could not locate a specific amendment rule for this query. "
            "Please search the Ease of Compliance to Maintain Registers under various Labour Laws Rules, 2017 directly."
        )

    chunk_block = []
    for c in target_chunks:
        replaced   = c.get("replaced_old_forms", [])
        new_forms  = c.get("new_forms_applicable", [])
        acts       = c.get("act_name", [])
        chunk_block.append(
            f"[Amendment Rule — Section {c.get('section', '')}]\n"
            f"Acts: {', '.join(acts)}\n"
            f"Description: {c.get('description', '')}\n"
            f"Old forms OMITTED: {', '.join(replaced)}\n"
            f"New forms NOW APPLICABLE: {', '.join(new_forms)}\n"
            f"Full text: {c.get('text', '')[:600]}"
        )

    chunks_text = "\n\n".join(chunk_block)

    response = await llm.ainvoke([
        SystemMessage(content=_AMENDMENT_SYSTEM),
        HumanMessage(content=(
            f"QUERY: {step_desc}\n\n"
            f"RETRIEVED AMENDMENT RULES:\n{chunks_text}\n\n"
            "Explain the form substitution clearly:"
        )),
    ])
    return response.content.strip()


# ===========================================================================
# SCHEDULE_QUERY handler  (NEW)
# ===========================================================================

_SCHEDULE_SYSTEM = """
You are an Indian Labour Law compliance specialist.
The user wants to know the complete list of NEW consolidated statutory registers
introduced by the Ease of Compliance to Maintain Registers under various Labour Laws Rules, 2017.

FORMAT YOUR ANSWER AS:
## Consolidated Registers Under Ease of Compliance Rules, 2017

The Ministry of Labour introduced [N] new consolidated forms (Schedule to the 2017 Rules)
that replace registers previously maintained under multiple labour laws:

**Form A — [Title]**
Acts covered: [list the labour laws whose registers Form A replaces]
Purpose: [purpose from the chunk]

**Form B — [Title]**
...and so on for each form.

## Key Benefit
[1–2 sentences on the rationalization purpose of the 2017 Rules]

RULES:
1. List ONLY forms found in the retrieved chunks. Do not invent forms.
2. Use exact form_name and form_title values from the data.
3. Mention which old act registers each form consolidates where that data is available.
""".strip()


async def _handle_schedule_query(
    form_chunks: list[dict],
    step_desc: str,
) -> str:
    """
    Handles queries like:
      - "What are the 5 new consolidated registers under Ease of Compliance 2017?"
      - "List Forms A through E"
    Retrieves ALL form_template chunks and presents them as a schedule.
    """
    llm = _get_llm()

    if not form_chunks:
        # Fall back to compliance_rules.json Schedule key if available
        rules  = _load_compliance_rules()
        sched  = rules.get("Schedule") or rules.get("schedule") or {}
        if sched:
            lines = ["## Consolidated Registers (from compliance_rules.json)\n"]
            for form_id, desc in sched.items():
                lines.append(f"**{form_id}:** {desc}")
            return "\n".join(lines)
        return (
            "No form template chunks were retrieved from the database. "
            "Please verify that the Ease_Of_Compliance_2017 Qdrant collection contains form_template chunks."
        )

    # Sort by form_name so Forms A→E appear in order
    sorted_chunks = sorted(form_chunks, key=lambda c: c.get("form_name", ""))

    chunk_block = []
    for c in sorted_chunks:
        chunk_block.append(
            f"[{c.get('form_name', 'Unknown Form')}]\n"
            f"Title: {c.get('form_title', '')}\n"
            f"Purpose: {c.get('purpose', '')}\n"
            f"Act(s): {', '.join(c.get('act_name', [])) or 'Multiple Acts'}"
        )

    chunks_text = "\n\n".join(chunk_block)

    response = await llm.ainvoke([
        SystemMessage(content=_SCHEDULE_SYSTEM),
        HumanMessage(content=(
            f"QUERY: {step_desc}\n\n"
            f"RETRIEVED FORM TEMPLATES ({len(sorted_chunks)} forms):\n{chunks_text}\n\n"
            "List all the consolidated registers clearly:"
        )),
    ])
    return response.content.strip()


# ===========================================================================
# PENALTY_LOOKUP handler
# ===========================================================================

_PENALTY_SYSTEM = """
You are an Indian Labour Law compliance penalty analyst.
Explain in plain English:
1. Which specific act/section creates the obligation
2. Exact penalty amounts (₹ amounts, imprisonment terms)
3. Who is liable (employer, manager, officer in default)
4. Whether the offence can be compounded
5. Enhanced penalties for repeat violations

Use ONLY the data provided. Never invent figures.
""".strip()


async def _handle_penalty_lookup(
    chunks: list[dict],
    step_desc: str,
    entity_memory: dict,
) -> str:
    llm = _get_llm()

    # Extract amendment_rule chunks (most likely to have penalty text)
    penalty_chunks = [c for c in chunks if c.get("chunk_type") == "amendment_rule"]
    all_chunks = penalty_chunks or chunks   # fallback to all if no amendments

    chunk_text = "\n\n".join(
        f"[{c.get('act_name', ['Unknown Act'])[0] if c.get('act_name') else 'Unknown'} — Section {c.get('section','')}]\n"
        f"{c.get('text','')[:600]}\n"
        f"Description: {c.get('description','')[:300]}"
        for c in all_chunks
    ) or "(No penalty provisions retrieved)"

    response = await llm.ainvoke([
        SystemMessage(content=_PENALTY_SYSTEM),
        HumanMessage(content=(
            f"QUERY: {step_desc}\n\n"
            f"RETRIEVED PENALTY PROVISIONS:\n{chunk_text}\n\n"
            "Explain the penalties clearly:"
        )),
    ])
    return response.content.strip()


# ===========================================================================
# FORM_GENERATE handler
# ===========================================================================

def _render_markdown_form(chunk: dict, entity_memory: dict, form_fields_collected: dict) -> tuple[str, list[str]]:
    """
    Render a compliance form using markdown_preview when no Jinja template exists.
    Returns (rendered_content, missing_field_names).
    Since markdown_preview is a table format, we return it as-is with a note
    about which fields the user needs to fill manually.
    """
    form_name  = chunk.get("form_name", "Form")
    form_title = chunk.get("form_title", "")
    purpose    = chunk.get("purpose", "")
    preview    = chunk.get("markdown_preview", "")

    # Build fill instructions from entity_memory
    filled_info = []
    for k, v in entity_memory.items():
        if v and not k.startswith("_") and k != "any_other":
            filled_info.append(f"- {k.replace('_',' ').title()}: {v}")
    for k, v in (entity_memory.get("any_other") or {}).items():
        if v:
            filled_info.append(f"- {k}: {v}")

    filled_block = "\n".join(filled_info) if filled_info else "(No employer details provided yet)"

    rendered = (
        f"# {form_name} — {form_title}\n\n"
        f"**Purpose:** {purpose}\n\n"
        f"**Legal Basis:** Ease of Compliance to Maintain Registers under various Labour Laws Rules, 2017 — Schedule\n\n"
        f"**Pre-filled details from your session:**\n{filled_block}\n\n"
        f"**Form Structure (statutory register format):**\n\n{preview}"
    )
    return rendered, []   # markdown forms have no slot-fill gaps — user fills at submission


def _render_jinja_form(jinja_tpl: str, entity_memory: dict, form_fields_collected: dict) -> tuple[str, list[str]]:
    """Render a Jinja2 template with available context. Returns (html, missing_var_names)."""
    from jinja2 import Environment, BaseLoader, Undefined

    class _SilentUndefined(Undefined):
        def __str__(self):           return f"[REQUIRED: {self._undefined_name}]"
        def __repr__(self):          return self.__str__()
        def __iter__(self):          return iter([])
        def __bool__(self):          return False

    env  = Environment(loader=BaseLoader(), undefined=_SilentUndefined)
    ctx  = {
        "today":        datetime.now().strftime("%d %B %Y"),
        "current_date": datetime.now().strftime("%d/%m/%Y"),
    }
    # Merge known values
    for k, v in (form_fields_collected or {}).items():
        if v:
            ctx[k] = v
    for k, v in (entity_memory or {}).items():
        if v and not k.startswith("_") and k != "any_other":
            ctx[k] = v

    try:
        rendered = env.from_string(jinja_tpl).render(**ctx)
    except Exception as e:
        logger.warning("[Compliance] Jinja render failed: %s", e)
        rendered = jinja_tpl

    missing = re.findall(r"\[REQUIRED:\s*([^\]]+)\]", rendered)
    return rendered, missing


def _render_pdf(html_content: str, form_name: str) -> str | None:
    try:
        from weasyprint import HTML
        safe   = re.sub(r"[^A-Za-z0-9_\-]", "_", form_name)
        ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname  = f"{safe}_{ts}.pdf"
        fpath  = PDF_OUTPUT_DIR / fname
        HTML(string=html_content).write_pdf(str(fpath))
        logger.info("[Compliance] PDF: %s", fpath)
        return fname
    except ImportError:
        return None
    except Exception as e:
        logger.error("[Compliance] PDF failed: %s", e)
        return None


async def _handle_form_generate(
    chunks: list[dict],
    step_desc: str,
    entity_memory: dict,
    form_fields_collected: dict,
) -> tuple[str, str | None, list[str]]:
    """
    Returns (draft_html_or_markdown, pdf_path_or_None, missing_var_names).
    """
    # Pick the form_template chunk
    form_chunks = [c for c in chunks if c.get("chunk_type") == "form_template"]
    best = form_chunks[0] if form_chunks else chunks[0] if chunks else None

    if not best:
        return "No matching compliance form found.", None, []

    form_name = best.get("form_name", step_desc)

    # Prefer inline jinja_template if present; fall back to jinja_template_reference lookup;
    # if neither available use markdown_preview
    jinja_inline = best.get("jinja_template", "") or ""
    jinja_ref    = best.get("jinja_template_reference", "") or ""

    if jinja_inline:
        rendered, missing = _render_jinja_form(jinja_inline, entity_memory, form_fields_collected)
        pdf_path = _render_pdf(rendered, form_name) if not missing else None
        return rendered, pdf_path, missing

    elif jinja_ref:
        # Template file referenced but not inline — can't load file at runtime,
        # fall back to markdown
        logger.info("[Compliance] Jinja ref '%s' found but not inline — using markdown", jinja_ref)
        rendered, missing = _render_markdown_form(best, entity_memory, form_fields_collected)
        return rendered, None, missing   # markdown can't generate PDF

    else:
        # No template at all — use markdown_preview
        rendered, missing = _render_markdown_form(best, entity_memory, form_fields_collected)
        return rendered, None, missing


# ===========================================================================
# Evidence builder
# ===========================================================================

def _chunks_to_evidence(chunks: list[dict]) -> list[EvidenceChunk]:
    evidence = []
    for c in chunks:
        acts    = c.get("act_name", [])
        act_str = acts[0] if acts else "Ease of Compliance 2017"
        section = c.get("section", c.get("form_name", ""))
        clause  = (
            c.get("text", "") or c.get("purpose", "") or c.get("description", "")
        )[:600]
        evidence.append(EvidenceChunk(
            act_name        = act_str,
            section_number  = section,
            clause_text     = clause,
            relevance_score = float(c.get("_score", 0.5)),
            source_chunk_id = c.get("form_name") or c.get("section") or "compliance",
        ))
    return evidence


def _memory_to_str(memory: dict) -> str:
    labels = {
        "employer_name": "Employer", "establishment_name": "Establishment",
        "user_role": "Role", "state_of_employment": "State",
        "monthly_basic_salary": "Salary (₹)",
    }
    lines = [f"- {label}: {memory[k]}" for k, label in labels.items() if memory.get(k)]
    for k, v in (memory.get("any_other") or {}).items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines) if lines else "(No employer context)"


# ===========================================================================
# LangGraph node
# ===========================================================================

async def compliance_node(state: GraphState) -> dict[str, Any]:
    """
    LangGraph node: Compliance Agent.

    Execution:
    1. Detect intent (CHECKLIST / FORM_GENERATE / AMENDMENT_QUERY / SCHEDULE_QUERY / PENALTY_LOOKUP)
    2. Search Ease_Of_Compliance_2017 Qdrant collection with appropriate filters
    3. For CHECKLIST: also check compliance_rules.json thresholds
    4. Generate response, update GraphState
    5. For FORM_GENERATE with completed form → set is_complete=True (bypass Synthesiser)
    """
    idx                   = state["current_step_index"]
    steps                 = list(state["plan_steps"])
    entity_memory         = state.get("entity_memory", {}) or {}
    form_fields_collected = dict(state.get("form_fields_collected", {}) or {})
    existing_ev           = list(state.get("evidence", []))
    messages              = list(state.get("messages", []))

    if idx >= len(steps):
        return {"current_step_index": idx + 1}

    step = steps[idx]
    steps[idx] = {**step, "status": "in_progress"}

    thought_start: ChatMessage = {
        "role":        "agent_thought",
        "content":     f"Compliance check: {step['description']}",
        "agent_label": "Compliance",
    }
    messages = messages + [thought_start]

    try:
        step_desc = step["description"]
        intent    = _detect_compliance_intent(step_desc)
        form_name = _extract_form_name(step_desc)

        logger.info("[Compliance] intent=%s | form=%s", intent, form_name)

        # ── SCHEDULE_QUERY: fetch all form_template chunks ─────────────────
        if intent == "SCHEDULE_QUERY":
            all_form_chunks = _search_all_form_templates()
            # Also try semantic search in case scroll misses any
            if not all_form_chunks:
                all_form_chunks = _search_compliance_db(step_desc, chunk_type_filter="form_template")

            thought_found: ChatMessage = {
                "role":        "agent_thought",
                "content":     f"Found {len(all_form_chunks)} form_template chunk(s) for schedule",
                "agent_label": "Compliance",
            }
            messages = messages + [thought_found]

            result_text    = await _handle_schedule_query(all_form_chunks, step_desc)
            new_evidence   = _chunks_to_evidence(all_form_chunks)
            result_summary = f"Schedule query: {len(all_form_chunks)} form(s) listed"
            steps[idx]     = {**steps[idx], "status": "complete", "result_summary": result_summary}

            thought_done: ChatMessage = {
                "role":        "agent_thought",
                "content":     result_summary,
                "agent_label": "Compliance",
            }
            return {
                "plan_steps":         steps,
                "current_step_index": idx + 1,
                "evidence":           existing_ev + new_evidence,
                "messages":           messages + [thought_done],
                # Synthesiser will format the final answer from result_text
            }

        # ── AMENDMENT_QUERY: look up substitution rules ────────────────────
        if intent == "AMENDMENT_QUERY":
            old_forms  = _extract_old_form_names(step_desc)
            old_filter = old_forms[0] if old_forms else None

            chunks = _search_compliance_db(
                step_desc,
                chunk_type_filter="amendment_rule",
                old_form_filter=old_filter,
            )
            # Broaden if nothing returned
            if not chunks:
                chunks = _search_compliance_db(step_desc, chunk_type_filter="amendment_rule")
            if not chunks:
                chunks = _search_compliance_db(step_desc)

            thought_found2: ChatMessage = {
                "role":        "agent_thought",
                "content":     f"Found {len(chunks)} amendment_rule chunk(s) for substitution query",
                "agent_label": "Compliance",
            }
            messages = messages + [thought_found2]

            result_text    = await _handle_amendment_query(chunks, step_desc, entity_memory)
            new_evidence   = _chunks_to_evidence(chunks)
            result_summary = f"Amendment query answered: {len(chunks)} rule(s) found"
            steps[idx]     = {**steps[idx], "status": "complete", "result_summary": result_summary}

            thought_done2: ChatMessage = {
                "role":        "agent_thought",
                "content":     result_summary,
                "agent_label": "Compliance",
            }
            return {
                "plan_steps":         steps,
                "current_step_index": idx + 1,
                "evidence":           existing_ev + new_evidence,
                "messages":           messages + [thought_done2],
            }

        # ── Standard Qdrant search for remaining intents ───────────────────
        chunk_type = "form_template" if intent == "FORM_GENERATE" else None
        chunks     = _search_compliance_db(
            step_desc,
            chunk_type_filter=chunk_type,
            form_name_filter=form_name if intent == "FORM_GENERATE" else None,
        )

        if not chunks:
            # Broaden search — remove filters
            chunks = _search_compliance_db(step_desc)

        thought_found3: ChatMessage = {
            "role":        "agent_thought",
            "content":     f"Found {len(chunks)} chunk(s) in Ease_Of_Compliance_2017",
            "agent_label": "Compliance",
        }
        messages = messages + [thought_found3]

        new_evidence = _chunks_to_evidence(chunks)

        # ── CHECKLIST ──────────────────────────────────────────────────────
        if intent == "CHECKLIST":
            applicable_schemes = _get_applicable_schemes(entity_memory)
            result_text = await _handle_checklist(chunks, step_desc, entity_memory, applicable_schemes)
            result_summary = f"Checklist generated ({len(applicable_schemes)} scheme(s) applicable)"
            steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

            thought_done3: ChatMessage = {
                "role":        "agent_thought",
                "content":     f"Compliance checklist complete. {result_summary}",
                "agent_label": "Compliance",
            }
            return {
                "plan_steps":         steps,
                "current_step_index": idx + 1,
                "evidence":           existing_ev + new_evidence,
                "messages":           messages + [thought_done3],
                # Don't set final_response here — Synthesiser will incorporate it
            }

        # ── PENALTY_LOOKUP ─────────────────────────────────────────────────
        elif intent == "PENALTY_LOOKUP":
            result_text = await _handle_penalty_lookup(chunks, step_desc, entity_memory)
            result_summary = "Penalty provisions retrieved"
            steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

            thought_done4: ChatMessage = {
                "role":        "agent_thought",
                "content":     f"Penalty lookup complete.\n{result_text[:300]}",
                "agent_label": "Compliance",
            }
            return {
                "plan_steps":         steps,
                "current_step_index": idx + 1,
                "evidence":           existing_ev + new_evidence,
                "messages":           messages + [thought_done4],
            }

        # ── FORM_GENERATE ──────────────────────────────────────────────────
        else:
            draft_content, pdf_path, missing = await _handle_form_generate(
                chunks, step_desc, entity_memory, form_fields_collected
            )

            if missing:
                # Ask user for missing fields
                questions = "\n".join(
                    f"{i+1}. **{m}** — please provide this value"
                    for i, m in enumerate(missing[:5])
                )
                result_summary = f"Form needs: {', '.join(missing[:3])}"
                steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

                clarif_question = (
                    f"I found the form **{form_name or 'compliance form'}** and it needs "
                    f"the following information:\n\n{questions}\n\n"
                    "Please reply with these details and I'll complete the form."
                )
                thought_miss: ChatMessage = {
                    "role":        "agent_thought",
                    "content":     f"Form needs: {', '.join(missing[:3])}",
                    "agent_label": "Compliance",
                }
                return {
                    "plan_steps":         steps,
                    "current_step_index": idx + 1,
                    "draft_html":         draft_content,
                    "evidence":           existing_ev + new_evidence,
                    "final_response":     clarif_question,
                    "is_complete":        True,   # pause for user input
                    "messages":           messages + [thought_miss],
                }

            else:
                # Form complete — bypass Synthesiser
                result_summary = f"{form_name or 'Form'} generated" + (" (PDF ready)" if pdf_path else "")
                steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

                final_resp = (
                    f"**{form_name or 'Compliance Form'}** has been generated successfully.\n\n"
                    + (f"Your PDF is ready to download.\n\n" if pdf_path else "")
                    + f"*Form generated under: Ease of Compliance to Maintain Registers under various Labour Laws Rules, 2017*"
                )

                thought_done5: ChatMessage = {
                    "role":        "agent_thought",
                    "content":     result_summary,
                    "agent_label": "Compliance",
                }
                return {
                    "plan_steps":         steps,
                    "current_step_index": idx + 1,
                    "draft_html":         draft_content,
                    "draft_pdf_path":     pdf_path,
                    "evidence":           existing_ev + new_evidence,
                    "final_response":     final_resp,
                    "is_complete":        True,   # bypass Synthesiser + Reviewer
                    "messages":           messages + [thought_done5],
                }

    except Exception as exc:
        logger.exception("[Compliance] Step %d failed: %s", idx, exc)
        steps[idx] = {**steps[idx], "status": "failed", "result_summary": str(exc)}
        return {
            "plan_steps":         steps,
            "current_step_index": idx + 1,
            "messages":           messages + [{
                "role":        "agent_thought",
                "content":     f"Compliance agent failed: {exc}",
                "agent_label": "Compliance",
            }],
            "error": f"Compliance error: {exc}",
        }