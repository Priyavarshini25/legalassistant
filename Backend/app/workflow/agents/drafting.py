"""
workflow/agents/drafting.py
============================
Drafting Agent — Rule Lookup + Form Generation with PDF output

Two execution paths:

  RULE_LOOKUP
    User asks about a specific rule (e.g. "Explain Rule 6 of Central Rules").
    → Searches Labor_central_rules with document_type=Rule filter.
    → Retrieves raw_text field.
    → LLM explains it in plain English, grounded in evidence[].

  FORM_DRAFT
    User wants a statutory form filled and downloaded.
    → First tries exact reference_id match (e.g. "Form D").
    → Falls back to RRF hybrid search if exact match fails.
    → Retrieves html_template + required_fields.
    → Checks entity_memory / form_fields_collected for known values.
    → Missing fields → LLM slot-fill from raw_query.
    → Still missing → sets clarification_needed + asks user directly.
    → Once all fields are filled → renders HTML → xhtml2pdf PDF.

Slot-fill loop:
    drafter → clarifier → drafter → ... exits when all fields filled OR 3 passes.

LangGraph contract:
  Input:  GraphState
  Output: partial GraphState dict
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from jinja2 import Environment, Undefined, BaseLoader
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Prefetch, FusionQuery, Fusion,
    Filter, FieldCondition, MatchValue,
)

from app.core.config import settings
from app.workflow.state import GraphState, ChatMessage
from app.workflow.agents.extractor import evidence_to_context_block, get_cited_sections

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CENTRAL_RULES_COLLECTION = "Labor_central_rules"
DENSE_VEC_NAME           = "dense_vector"
SPARSE_VEC_NAME          = "sparse_vector"
TOP_K                    = 8
PDF_OUTPUT_DIR           = Path(os.getenv("PDF_OUTPUT_DIR", "files")).resolve()
PDF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SLOT_FILL_PASSES = 3

# ---------------------------------------------------------------------------
# Key synonym normalisation
# ---------------------------------------------------------------------------

KEY_SYNONYMS: dict[str, str] = {
    "company": "employer_name", "company_name": "employer_name",
    "employer": "employer_name", "organization": "employer_name",
    "firm": "employer_name", "establishment": "employer_name",
    "worker": "employee_name", "workman": "employee_name",
    "employee": "employee_name",
    "date_of_joining": "join_date", "joining_date": "join_date", "doj": "join_date",
    "date": "deadline", "submission_date": "deadline",
    "by_date": "deadline", "due_date": "deadline",
    "wages": "salary", "pay": "salary", "remuneration": "salary",
    "position": "designation", "role": "designation",
    "dept": "department", "division": "department",
    "notice": "notice_period", "notice_days": "notice_period",
    "cause": "reason", "grounds": "reason",
    "city": "place", "location": "place",
    # Form D specific synonyms
    "disputing_parties": "party_a_name",
    "disputing_party": "party_a_name",
    "party_a": "party_a_name",
    "opposing_parties": "party_b_name",
    "opposing_party": "party_b_name",
    "party_b": "party_b_name",
    "respondent": "party_b_name",
    "board_or_court": "board_or_court",
}


def _norm(key: str) -> str:
    return KEY_SYNONYMS.get(key.lower().strip(), key.lower().strip())


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_qdrant: QdrantClient | None = None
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


def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.OLLAMA_MODEL,
        temperature=0,
        base_url=settings.OLLAMA_BASE_URL,
    )


# ---------------------------------------------------------------------------
# Exact form name extraction
# ---------------------------------------------------------------------------

_FORM_NAME_RE = re.compile(r'\bform\s+([A-Z0-9][\w\-]*)\b', re.IGNORECASE)


def _extract_requested_form(text: str) -> str | None:
    m = _FORM_NAME_RE.search(text)
    if m:
        return f"Form {m.group(1).upper()}"
    return None


# ---------------------------------------------------------------------------
# Similarity-based reranking
# ---------------------------------------------------------------------------

def _best_candidate(chunks: list[dict], requested_form: str | None) -> dict:
    if not chunks:
        raise ValueError("Empty candidate list")
    if requested_form is None:
        return chunks[0]

    def _sim(chunk: dict) -> float:
        ref = (chunk.get("reference_id") or "").strip().upper()
        req = requested_form.upper()
        if ref == req:
            return 2.0
        return SequenceMatcher(None, req, ref).ratio()

    ranked = sorted(chunks, key=_sim, reverse=True)
    best = ranked[0]
    logger.info(
        "[Drafting] Reranked for '%s': %s → picked '%s'",
        requested_form,
        [c.get("reference_id") for c in ranked[:4]],
        best.get("reference_id"),
    )
    return best


# ---------------------------------------------------------------------------
# Two-phase retrieval: exact filter first, RRF fallback
# ---------------------------------------------------------------------------

def _search_central_rules(
    query: str,
    doc_type: str | None = None,
    requested_form: str | None = None,
) -> list[dict]:
    client = _get_qdrant()

    # Phase 1: exact reference_id match
    if requested_form and doc_type in ("Form", None):
        exact_filter = Filter(must=[
            FieldCondition(key="reference_id", match=MatchValue(value=requested_form)),
        ])
        if doc_type:
            exact_filter.must.append(
                FieldCondition(key="document_type", match=MatchValue(value=doc_type))
            )
        try:
            pts = client.scroll(
                collection_name=CENTRAL_RULES_COLLECTION,
                scroll_filter=exact_filter,
                limit=5,
                with_payload=True,
            )[0]
            if pts:
                logger.info("[Drafting] Exact filter for '%s' → %d hit(s)", requested_form, len(pts))
                return [dict(pt.payload or {}, _score=1.0) for pt in pts]
        except Exception as e:
            logger.warning("[Drafting] Exact filter failed: %s", e)

    # Phase 2: RRF hybrid
    vec = _encode(query)
    qdrant_filter = None
    if doc_type:
        qdrant_filter = Filter(must=[
            FieldCondition(key="document_type", match=MatchValue(value=doc_type))
        ])

    try:
        results = client.query_points(
            collection_name=CENTRAL_RULES_COLLECTION,
            prefetch=[
                Prefetch(query=vec, using=DENSE_VEC_NAME,  filter=qdrant_filter, limit=20),
                Prefetch(query=vec, using=SPARSE_VEC_NAME, filter=qdrant_filter, limit=20),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=TOP_K, with_payload=True,
        ).points
        chunks = [dict(pt.payload or {}, _score=float(pt.score)) for pt in results]
        logger.info("[Drafting] RRF (%s): %d results", doc_type or "all", len(chunks))
        return chunks
    except Exception as e:
        logger.warning("[Drafting] RRF failed: %s — dense fallback", e)
        try:
            results = client.query_points(
                collection_name=CENTRAL_RULES_COLLECTION,
                query=vec, using=DENSE_VEC_NAME,
                query_filter=qdrant_filter,
                limit=TOP_K, with_payload=True,
            ).points
            return [dict(pt.payload or {}, _score=float(pt.score)) for pt in results]
        except Exception as e2:
            logger.error("[Drafting] All searches failed: %s", e2)
            return []


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------

_FORM_SIGNALS = re.compile(
    r"\b(draft|generate|fill|create|write|prepare|download|pdf|form|notice|letter)\b",
    re.IGNORECASE,
)


def _detect_intent(step_description: str, doc_type: str) -> str:
    if doc_type == "Form":
        return "FORM_DRAFT"
    if _FORM_SIGNALS.search(step_description):
        return "FORM_DRAFT"
    return "RULE_LOOKUP"


# ---------------------------------------------------------------------------
# Normalise collection hint from planner
# ---------------------------------------------------------------------------

def _resolve_doc_type(collection: str) -> str | None:
    mapping = {
        "forms": "Form", "form": "Form",
        "central_rules": "Rule", "rule": "Rule", "rules": "Rule",
    }
    return mapping.get((collection or "").lower().strip())


# ---------------------------------------------------------------------------
# RULE_LOOKUP handler
# ---------------------------------------------------------------------------

_RULE_EXPLAIN_SYSTEM = """
You are an Indian Labour Law expert explaining a specific procedural rule to a user.

RULES:
1. Explain what the rule requires in plain English (max 200 words).
2. Cite the rule number and act name EXACTLY as given in RULE TEXT.
3. State: who is obligated, what they must do, by when, and the penalty if any.
4. Cite section numbers ONLY from the EVIDENCE block. Never invent.
5. Output plain prose — no bullet lists unless explicitly asked.
""".strip()


async def _explain_rule(chunk: dict, step_desc: str, evidence_block: str) -> str:
    llm      = _get_llm()
    raw_text = chunk.get("raw_text", "") or chunk.get("description", "")
    ref_id   = chunk.get("reference_id", "")
    act      = chunk.get("act", "") or chunk.get("parent_act", "")

    response = await llm.ainvoke([
        SystemMessage(content=_RULE_EXPLAIN_SYSTEM),
        HumanMessage(content=(
            f"TASK: {step_desc}\n\n"
            f"RULE: {ref_id} | ACT: {act}\n"
            f"RULE TEXT:\n{raw_text[:1500]}\n\n"
            f"VERIFIED EVIDENCE:\n{evidence_block}\n\n"
            "Explain this rule clearly."
        )),
    ])
    return response.content.strip()


# ---------------------------------------------------------------------------
# FORM_DRAFT — Jinja2 helpers
# ---------------------------------------------------------------------------

class _SilentUndefined(Undefined):
    """Return [REQUIRED: var_name] for missing template variables."""
    def __str__(self):           return f"[REQUIRED: {self._undefined_name}]"
    def __repr__(self):          return self.__str__()
    def __iter__(self):          return iter([])
    def __bool__(self):          return False
    def __getattr__(self, name): return self
    def __getitem__(self, key):  return self


_jinja_env = Environment(loader=BaseLoader(), undefined=_SilentUndefined)


def _render_html(template_str: str, context: dict) -> str:
    try:
        tmpl = _jinja_env.from_string(template_str)
        return tmpl.render(**context)
    except Exception as e:
        logger.warning("[Drafting] Jinja2 render error: %s", e)
        return template_str


def _build_render_context(
    required_fields: list[dict],
    entity_memory: dict,
    calculated_dues: dict,
    form_fields_collected: dict,
) -> tuple[dict, list[dict]]:
    """
    Merge all known values into a render context.
    Returns (context_dict, still_missing_fields).
    """
    context: dict = {
        "today":        datetime.now().strftime("%d %B %Y"),
        "current_date": datetime.now().strftime("%d/%m/%Y"),
        "current_year": datetime.now().strftime("%Y"),
    }

    # Priority 1: form_fields_collected (from previous Clarifier passes)
    for k, v in (form_fields_collected or {}).items():
        if v is not None:
            context[_norm(k)] = v
            context[k] = v

    # Priority 2: entity_memory
    for k, v in (entity_memory or {}).items():
        if v is not None and not k.startswith("_") and k != "any_other":
            nk = _norm(k)
            if nk not in context:
                context[nk] = v
            if k not in context:
                context[k] = v

    # Priority 3: any_other catch-all inside entity_memory
    for k, v in (entity_memory.get("any_other") or {}).items():
        if v is not None:
            nk = _norm(k)
            if nk not in context:
                context[nk] = v

    # Priority 4: calculated dues
    for k, v in (calculated_dues or {}).items():
        if k not in context:
            context[k] = v

    # ── Date/time splitting ────────────────────────────────────────────────
    # Split hearing_date ("15 November 2025") → day_of_hearing + month_of_hearing
    if "hearing_date" in context and "day_of_hearing" not in context:
        try:
            hd = datetime.strptime(str(context["hearing_date"]), "%d %B %Y")
            context["day_of_hearing"]   = str(hd.day)
            context["month_of_hearing"] = hd.strftime("%B")
        except Exception:
            # Try alternate format DD/MM/YYYY
            try:
                hd = datetime.strptime(str(context["hearing_date"]), "%d/%m/%Y")
                context["day_of_hearing"]   = str(hd.day)
                context["month_of_hearing"] = hd.strftime("%B")
            except Exception:
                pass

    # Split time_of_hearing ("10:30 AM") → clean time + time_period (fore/after)
    if "time_of_hearing" in context and "time_period" not in context:
        t = str(context["time_of_hearing"]).strip()
        if "AM" in t.upper():
            context["time_period"]    = "fore"
            context["time_of_hearing"] = t.upper().replace("AM", "").strip()
        elif "PM" in t.upper():
            context["time_period"]    = "after"
            context["time_of_hearing"] = t.upper().replace("PM", "").strip()

    # ── Check missing fields ───────────────────────────────────────────────
    # Check both the exact var_name AND its normalised synonym in context
    missing: list[dict] = []
    for field in required_fields:
        var_name = field.get("var_name", "")
        if not var_name:
            continue
        normed = _norm(var_name)
        if var_name not in context and normed not in context:
            missing.append(field)

    return context, missing


# ---------------------------------------------------------------------------
# LLM slot-fill
# ---------------------------------------------------------------------------

_SLOT_FILL_SYSTEM = """
You are a Senior Indian Labour Law Advocate filling a legal form template.

You receive: form details, legal evidence, entity memory, already-filled fields, AND the user's request.

Your task: Extract or infer values for the EMPTY FIELDS primarily from the USER'S REQUEST.

CRITICAL RULES:
1. Only cite Act sections present in the EVIDENCE block. Never invent sections.
2. Date format: DD Month YYYY (e.g. 15 November 2025).
3. Output ONLY valid JSON: {"filled_fields": {"var_name": "value"}}
4. Use the EXACT var_name keys as given in FIELDS TO FILL — do not rename them.
5. Do not output markdown, explanation, or any text outside the JSON.
""".strip()


async def _llm_slot_fill(
    ref_id: str,
    required_fields: list[dict],
    missing: list[dict],
    context: dict,
    evidence_block: str,
    user_query: str,
) -> dict[str, str]:
    if not missing:
        return {}

    llm = _get_llm()
    missing_desc = "\n".join(
        f'  {f["var_name"]} ({f.get("var_type","string")}): {f.get("prompt_user","")}'
        for f in missing
    )
    filled_desc = json.dumps(
        {k: v for k, v in context.items()
         if not k.startswith("_") and k not in ("today", "current_date", "current_year")},
        indent=2, default=str,
    )[:800]

    try:
        response = await llm.ainvoke([
            SystemMessage(content=_SLOT_FILL_SYSTEM),
            HumanMessage(content=(
                f"FORM: {ref_id}\n\n"
                f"USER REQUEST (primary source — extract answers from here):\n{user_query}\n\n"
                f"FIELDS TO FILL (use these exact key names in your JSON output):\n{missing_desc}\n\n"
                f"ALREADY FILLED:\n{filled_desc}\n\n"
                f"VERIFIED EVIDENCE:\n{evidence_block[:1500]}\n\n"
                "Output JSON only. No explanation."
            )),
        ])
        raw = response.content.strip()
        # Strip markdown fences if present
        raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE).strip()
        raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)
        return parsed.get("filled_fields", {})
    except Exception as e:
        logger.warning("[Drafting] LLM slot-fill failed: %s", e)
        return {}


# ---------------------------------------------------------------------------
# Hallucination-safe evidence injection
# ---------------------------------------------------------------------------

def _build_form_evidence(chunk: dict, ref_id: str) -> dict:
    act_name = chunk.get("act") or chunk.get("parent_act") or "Applicable Labour Act"

    combined_text = " ".join(filter(None, [
        chunk.get("raw_text", ""),
        chunk.get("description", ""),
        chunk.get("title", ""),
        chunk.get("act", ""),
        chunk.get("parent_act", ""),
    ]))

    section_tokens = re.findall(
        r'\b(?:Section|Sec|Rule|§|Art(?:icle)?|Clause)\s*[\d]+[A-Z]?(?:\([^\)]+\))?\b'
        r'|\b\d{1,3}[A-Z]?(?:\(\d+\))?\b',
        combined_text,
        re.IGNORECASE,
    )
    section_tokens = list({ref_id} | set(section_tokens))

    return {
        "act_name":         act_name,
        "section_number":   ref_id,
        "allowed_sections": section_tokens,
        "clause_text": (
            f"{ref_id} under {act_name}. "
            f"Purpose: {chunk.get('description', '')}. "
            f"Sections referenced: {', '.join(section_tokens[:10])}."
        ),
        "relevance_score": 1.0,
        "source_chunk_id": ref_id,
        "raw_text":        (chunk.get("raw_text") or "")[:800],
    }


# ---------------------------------------------------------------------------
# Clarification question builder
# ---------------------------------------------------------------------------

def _build_clarification_question(ref_id: str, missing_fields: list[dict]) -> str:
    lines = [
        f"I found **{ref_id}** and I'm ready to fill it out. "
        "I just need a few more details from you:\n"
    ]
    for i, f in enumerate(missing_fields, 1):
        prompt = f.get("prompt_user") or f.get("var_name", "")
        var    = f.get("var_name", "")
        lines.append(f"{i}. **{prompt}** (`{var}`)")
    lines.append(
        "\nPlease reply with these details and I'll generate the completed form and PDF for you."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PDF rendering
# FIX: returns "/files/<fname>" — the full URL path.
# drafting_node stores this directly in draft_pdf_path; no further wrapping.
# ---------------------------------------------------------------------------

def _render_pdf(html_content: str, form_name: str) -> str | None:
    """
    Renders html_content to PDF using xhtml2pdf.
    Returns the URL path "/files/<filename>" that FastAPI's StaticFiles serves,
    or None on failure.
    """
    try:
        from xhtml2pdf import pisa

        safe  = re.sub(r"[^A-Za-z0-9_\-]", "_", form_name)
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{safe}_{ts}.pdf"
        fpath = PDF_OUTPUT_DIR / fname

        with open(fpath, "w+b") as pdf_file:
            pisa_status = pisa.CreatePDF(html_content, dest=pdf_file)

        if pisa_status.err:
            logger.error("[Drafting] xhtml2pdf error flags: %s", pisa_status.err)
            return None

        logger.info("[Drafting] PDF saved: %s", fpath)
        # Return the URL path that FastAPI /files mount serves.
        # The frontend should use:  BASE_URL + pdf_path  (e.g. http://localhost:8000/files/Form_D_....pdf)
        return f"/files/{fname}"

    except ImportError:
        logger.warning("[Drafting] xhtml2pdf not installed — PDF skipped")
        return None
    except Exception as e:
        logger.error("[Drafting] PDF generation failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# Core form-draft handler
# ---------------------------------------------------------------------------

async def _handle_form_draft(
    chunk: dict,
    step_desc: str,
    entity_memory: dict,
    calculated_dues: dict,
    form_fields_collected: dict,
    evidence_block: str,
    pass_number: int,
    raw_query: str = "",
) -> tuple[str, list[dict], str | None]:
    """
    Slot-fill and render the HTML form template.
    Returns: (rendered_html, still_missing_fields, pdf_url_path_or_None)
    """
    ref_id = chunk.get("reference_id", "unknown")

    # ── 1. Get HTML template from chunk ───────────────────────────────────
    html_tpl = chunk.get("html_template", "") or ""
    logger.info("[Drafting] html_template first 120 chars: %s", repr(html_tpl[:120]))

    # Unescape if double-JSON-encoded (starts with a quote char)
    if html_tpl and html_tpl.strip().startswith('"'):
        try:
            html_tpl = json.loads(html_tpl)
        except Exception:
            pass

    # Guard: if it still doesn't look like HTML, discard and use LLM fallback
    if html_tpl and not html_tpl.strip().startswith("<"):
        logger.error(
            "[Drafting] html_template is not HTML for %s — preview: %s...",
            ref_id, html_tpl[:120],
        )
        html_tpl = ""

    # ── 2. Parse required_fields ──────────────────────────────────────────
    raw_rf = chunk.get("required_fields", "[]") or "[]"
    if isinstance(raw_rf, str):
        try:
            required_fields = json.loads(raw_rf)
        except Exception as e:
            logger.error("[Drafting] Failed to parse required_fields for %s: %s", ref_id, e)
            required_fields = []
    else:
        required_fields = raw_rf

    logger.info("[Drafting] required_fields var_names: %s", [f.get("var_name") for f in required_fields])

    # ── 3. Build initial render context ──────────────────────────────────
    context, missing = _build_render_context(
        required_fields, entity_memory, calculated_dues, form_fields_collected
    )

    logger.info("[Drafting] Context keys after build: %s", list(context.keys()))
    logger.info("[Drafting] Missing fields before LLM: %s", [f.get("var_name") for f in missing])

    # ── 4. LLM slot-fill for remaining missing fields ─────────────────────
    if missing and pass_number <= MAX_SLOT_FILL_PASSES:
        llm_filled = await _llm_slot_fill(
            ref_id, required_fields, missing, context, evidence_block, raw_query
        )
        logger.info("[Drafting] LLM filled: %s", llm_filled)

        for k, v in llm_filled.items():
            if v:
                context[k]       = v   # exact key the LLM used
                context[_norm(k)] = v  # normalised synonym

        # Recheck missing after LLM inference
        _, missing = _build_render_context(
            required_fields, entity_memory, calculated_dues, context
        )
        logger.info("[Drafting] Missing fields after LLM: %s", [f.get("var_name") for f in missing])

    # ── 5. Render HTML ────────────────────────────────────────────────────
    if html_tpl:
        rendered = _render_html(html_tpl, context)
    else:
        # LLM fallback — only if no template stored in Qdrant
        llm  = _get_llm()
        resp = await llm.ainvoke([
            SystemMessage(content=(
                "You are a legal document formatter. "
                "Output ONLY valid HTML for the given legal form. "
                "No JSON, no markdown, no explanation. Start with <!DOCTYPE html>."
            )),
            HumanMessage(content=(
                f"Draft Form {ref_id} as a complete HTML document.\n"
                f"Form description: {chunk.get('description', '')}\n"
                f"Fill in these values:\n"
                f"{json.dumps({k: v for k, v in context.items() if not k.startswith('_')}, indent=2, default=str)[:800]}\n"
                "Output only the HTML. Begin with <!DOCTYPE html>."
            )),
        ])
        rendered = resp.content.strip()
        # Strip accidental markdown code fences
        rendered = re.sub(r"^```(?:html)?", "", rendered, flags=re.MULTILINE).strip()
        rendered = re.sub(r"```$", "", rendered, flags=re.MULTILINE).strip()

    # ── 6. Detect unfilled [REQUIRED: …] markers ─────────────────────────
    # These appear when Jinja2 couldn't find a variable in the context.
    remaining_markers = re.findall(r"\[REQUIRED:\s*([^\]]+)\]", rendered)
    if remaining_markers:
        logger.warning("[Drafting] Unfilled markers in rendered HTML: %s", remaining_markers)
        # still_missing = fields whose var_name appears in any remaining marker
        still_missing = [
            f for f in (missing or [])
            if any(f["var_name"] in m for m in remaining_markers)
        ]
        # If missing list is empty but markers remain, rebuild from markers
        if not still_missing:
            still_missing = [{"var_name": m.strip(), "prompt_user": m.strip()} for m in remaining_markers]
    else:
        still_missing = missing  # use the already-computed missing list

    logger.info("[Drafting] still_missing final: %s", [f.get("var_name") for f in still_missing])

    # ── 7. Generate PDF only when fully filled ────────────────────────────
    pdf_path = None
    if not still_missing:
        pdf_path = _render_pdf(rendered, ref_id)
    
    return rendered, still_missing, pdf_path


# ---------------------------------------------------------------------------
# LangGraph node — entry point
# ---------------------------------------------------------------------------

async def drafting_node(state: GraphState) -> dict[str, Any]:
    """
    LangGraph node: Drafting Agent.
    """
    idx                   = state["current_step_index"]
    steps                 = list(state["plan_steps"])
    entity_memory         = state.get("entity_memory", {}) or {}
    calculated_dues       = state.get("calculated_dues", {}) or {}
    evidence              = state.get("evidence", [])
    form_fields_collected = dict(state.get("form_fields_collected", {}) or {})
    existing_clarif       = list(state.get("clarification_needed", []))
    messages              = list(state.get("messages", []))
    draft_pass_count      = state.get("draft_pass_count", 0) or 0

    if idx >= len(steps):
        return {"current_step_index": idx + 1}

    step       = steps[idx]
    steps[idx] = {**step, "status": "in_progress"}

    messages = messages + [{
        "role": "agent_thought",
        "content": f"Drafting: {step['description']}",
        "agent_label": "Drafter",
    }]

    try:
        evidence_block = evidence_to_context_block(evidence)

        # ── 1. Determine search parameters ────────────────────────────────
        collection     = (step.get("collection") or "").lower().strip()
        doc_type       = _resolve_doc_type(collection)
        step_desc      = step["description"]
        raw_query      = state.get("raw_query", "") or ""
        resolved_query = state.get("resolved_query", "") or ""

        requested_form = (
            _extract_requested_form(step_desc)
            or _extract_requested_form(resolved_query)
            or _extract_requested_form(raw_query)
        )

        if requested_form and doc_type is None:
            doc_type = "Form"

        search_query = requested_form or step_desc

        logger.info(
            "[Drafting] requested_form=%s | doc_type=%s | query='%s'",
            requested_form, doc_type, search_query,
        )

        # ── 2. Retrieve candidates ─────────────────────────────────────────
        chunks = _search_central_rules(search_query, doc_type, requested_form)

        if not chunks:
            msg = f"No matching rule or form found for: {step_desc}"
            steps[idx] = {**steps[idx], "status": "complete", "result_summary": "No match found"}
            return {
                "plan_steps":         steps,
                "current_step_index": idx + 1,
                "draft_html":         msg,
                "messages":           messages + [{"role": "agent_thought", "content": msg, "agent_label": "Drafter"}],
            }

        # ── 3. Pick best candidate ─────────────────────────────────────────
        best     = _best_candidate(chunks, requested_form)
        doc_type = best.get("document_type", "Rule")
        ref_id   = best.get("reference_id", "unknown")
        intent   = _detect_intent(step_desc, doc_type)

        messages = messages + [{
            "role": "agent_thought",
            "content": f"Found form: {ref_id} — slot-filling required fields",
            "agent_label": "Drafter",
        }]

        logger.info(
            "[Drafting] intent=%s | ref=%s | doc_type=%s | pass=%d",
            intent, ref_id, doc_type, draft_pass_count,
        )

        # ── 4A. RULE_LOOKUP path ───────────────────────────────────────────
        if intent == "RULE_LOOKUP":
            draft_text      = await _explain_rule(best, step_desc, evidence_block)
            still_missing   = []
            pdf_path        = None
            result_summary  = f"Explained {ref_id}"
            clarif_question = None

        # ── 4B. FORM_DRAFT path ────────────────────────────────────────────
        else:
            draft_text, still_missing, pdf_path = await _handle_form_draft(
                chunk                = best,
                step_desc            = step_desc,
                entity_memory        = entity_memory,
                calculated_dues      = calculated_dues,
                form_fields_collected= form_fields_collected,
                evidence_block       = evidence_block,
                pass_number          = draft_pass_count + 1,
                raw_query            = raw_query,
            )

            if still_missing:
                clarif_question = _build_clarification_question(ref_id, still_missing)
                missing_names   = [f["var_name"] for f in still_missing]
                messages = messages + [{
                    "role": "agent_thought",
                    "content": (
                        f"{ref_id} needs {len(still_missing)} more field(s): "
                        f"{', '.join(missing_names[:5])}"
                    ),
                    "agent_label": "Drafter",
                }]
                result_summary = (
                    f"{ref_id}: {len(still_missing)} field(s) still needed — "
                    f"{', '.join(missing_names[:3])}"
                )
            else:
                clarif_question = None
                result_summary  = (
                    f"{ref_id}: all fields filled"
                    + (" — PDF generated" if pdf_path else " — PDF unavailable")
                )
                if pdf_path:
                    messages = messages + [{
                        "role": "agent_thought",
                        "content": f"PDF generated: {pdf_path}",
                        "agent_label": "Drafter",
                    }]

        steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

        # Merge newly collected form fields into accumulated state
        updated_collected = dict(form_fields_collected)
        for k, v in (entity_memory or {}).items():
            if v and not k.startswith("_"):
                updated_collected[_norm(k)] = v

        still_missing_names = [f["var_name"] for f in still_missing]
        new_clarif = existing_clarif + [v for v in still_missing_names if v not in existing_clarif]

        messages = messages + [{
            "role": "agent_thought",
            "content": f"Drafting complete: {result_summary}",
            "agent_label": "Drafter",
        }]

        form_evidence    = _build_form_evidence(best, ref_id)
        updated_evidence = list(evidence) + [form_evidence]

        # ── Build state update ─────────────────────────────────────────────
        # NOTE: pdf_path already contains the full URL path "/files/<fname>"
        # from _render_pdf(). Store it directly — do NOT wrap with /files/ again.
        update: dict[str, Any] = {
            "plan_steps":            steps,
            "current_step_index":    idx + 1,
            "draft_html":            draft_text,
            "draft_pdf_path":        pdf_path,           # e.g. "/files/Form_D_20260426_184709.pdf"
            "clarification_needed":  new_clarif,
            "form_fields_collected": updated_collected,
            "draft_pass_count":      draft_pass_count + 1,
            "evidence":              updated_evidence,
            "messages":              messages,
        }

        if intent == "FORM_DRAFT":
            if clarif_question:
                update["final_response"] = clarif_question
                update["is_complete"]    = True

            elif pdf_path:
                # pdf_path is already "/files/Form_D_....pdf"
                # Frontend download URL = BASE_URL + pdf_path
                # e.g. http://localhost:8000/files/Form_D_....pdf  ✓
                update["final_response"] = (
                    f"**{ref_id}** has been completed and your PDF is ready to download.\n\n"
                    f"All required fields have been filled. "
                    f"Click the download button above to save your document.\n\n"
                    f"*Form generated under: {best.get('act', best.get('parent_act', 'Applicable Labour Act'))}*"
                )
                update["is_complete"] = True

            else:
                update["final_response"] = (
                    f"**{ref_id}** has been filled out. "
                    f"PDF generation is not available on this server, "
                    f"but you can view the completed form above."
                )
                update["is_complete"] = True

        return update

    except Exception as exc:
        logger.exception("[Drafting] Step %d failed: %s", idx, exc)
        steps[idx] = {**steps[idx], "status": "failed", "result_summary": str(exc)}
        return {
            "plan_steps":         steps,
            "current_step_index": idx + 1,
            "messages":           messages + [{
                "role": "agent_thought",
                "content": f"Drafting failed: {exc}",
                "agent_label": "Drafter",
            }],
            "error": f"Drafting error: {exc}",
        }