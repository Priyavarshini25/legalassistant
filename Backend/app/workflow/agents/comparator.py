"""
workflow/agents/comparator.py
==============================
Comparator Agent — Old vs New Labour Law Comparison

ALL BUGS FIXED (including new bugs found from live execution log):

FIX 1 — [CRITICAL] _find_section_mappings free-text fallback matches wrong acts
  Root cause: The free-text fallback tokenises ALL act names in the JSON and matches
  any 3+ char token. For the query "Equal Remuneration Act Section 4 and 5", tokens
  like "section", "equal", "code", "wages" all match entries from EVERY act in the
  file (Minimum Wages Act Section 4, Payment of Wages Act Section 5, etc.), returning
  5 irrelevant mappings instead of the correct Equal Remuneration Act entry.

  The log proved this: "5 section mapping(s)" were returned but the answer was wrong.
  The correct match (ERA Section 4 and 5 → Wages Code Section 3) was buried or
  overridden by noise from other acts.

  Fix: Added act_name filtering BEFORE token matching. If the query contains a
  recognisable act name (via `_detect_act_name`), only mappings from that act's
  parent key are considered in Pass 2. This eliminates cross-act pollution.

FIX 2 — [CRITICAL] _synthesise LLM prompt has no fallback guidance for 0-chunk queries
  Root cause: When Qdrant returns 0 chunks (section-mapping-only queries like "what
  is Section 4 of ERA equivalent to in new code"), the LLM receives:
    A) COMPARISON CHUNKS: "(No comparison chunks retrieved)"
    B) REPEAL DATA: (repeal entry for Wages Code — irrelevant noise)
    C) SECTION MAPPINGS: (5 mappings, mostly wrong ones due to FIX 1)
  The LLM system prompt says "Use ALL sources that are relevant" but gives no
  instruction for what to do when chunks are absent. The LLM either hallucinates
  or produces a generic repeal summary instead of reading the section map.

  Fix: Added explicit section in system prompt: "SECTION-MAPPING-ONLY QUERIES: When
  comparison chunks are absent but section mappings exist, answer ONLY from the
  section mapping table." Also added a pre-synthesis check — if chunks is empty but
  section_mappings is non-empty, inject a PRIORITY NOTE into the human turn.

FIX 3 — [CRITICAL] _find_section_mappings Pass 1 misses "Section 4 and 5" compound
  Root cause: Pass 1 does an exact substring match of each `old_section` value against
  the user's old_sections list. The user query produces old_sections = ["Section 4",
  "Section 5"] (extracted individually), but the JSON has `"old_section": "Section 4
  and 5"` as a single compound string. Neither "Section 4" nor "Section 5" is a
  substring of "Section 4 and 5" in the right direction (the check was:
  `sec.lower() in old_sec` — "section 4" IS in "section 4 and 5" → this should
  actually work).

  Deeper issue: old_sections fed to _find_section_mappings come from Qdrant chunks
  (which returned 0) and from existing GraphState evidence. Since both are empty for
  this query, old_sections = [] → Pass 1 produces nothing. Only Pass 2 runs, and
  Pass 2 has the cross-act pollution from FIX 1.

  Fix: Extract old_sections ALSO from the step description itself using a regex,
  not just from retrieved chunks. Added `_extract_sections_from_text(step_description)`
  called before both lookup functions.

FIX 4 — [EXISTING] _search_comparator_db filter fallback (from previous fix session)
  Already fixed in prior session — kept as-is.

FIX 5 — [EXISTING] tool_hint "comparator" → "compare" (from prior session)
  Lives in planner.py — not repeated here.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchAny,
    MatchValue,
    Prefetch,
    FusionQuery,
    Fusion,
)

from app.core.config import settings
from app.workflow.state import GraphState, EvidenceChunk, ChatMessage

logger = logging.getLogger(__name__)


# ===========================================================================
# Config
# ===========================================================================

COMPARATOR_COLLECTION = "comparator_labour_codes"
DENSE_VEC_NAME        = "dense_vector"
SPARSE_VEC_NAME       = "sparse_vector"
TOP_K                 = 8

_DATA_DIR         = Path(__file__).parent.parent / "data"
_REPEAL_JSON_PATH = _DATA_DIR / "repeal.json"
_SECTION_MAP_PATH = _DATA_DIR / "section_mapping.json"


# ===========================================================================
# Data loaders — cached after first load
# ===========================================================================

_repeal_data:      list[dict] | None = None
_section_map_data: dict | None = None   # FIX 1: keep as dict, not flattened list


def _load_repeal() -> list[dict]:
    global _repeal_data
    if _repeal_data is not None:
        return _repeal_data
    if _REPEAL_JSON_PATH.exists():
        try:
            with open(_REPEAL_JSON_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            _repeal_data = raw if isinstance(raw, list) else [raw]
            logger.info("[Comparator] repeal.json: %d entries loaded", len(_repeal_data))
        except Exception as exc:
            logger.warning("[Comparator] Failed to load repeal.json: %s", exc)
            _repeal_data = []
    else:
        logger.warning("[Comparator] repeal.json not found at %s", _REPEAL_JSON_PATH)
        _repeal_data = []
    return _repeal_data


def _load_section_map() -> dict:
    """
    FIX 1: Load section_mapping.json as a dict keyed by old act name.
    Previous version flattened it into a list which destroyed the parent-act
    key needed for act-scoped filtering.
    """
    global _section_map_data
    if _section_map_data is not None:
        return _section_map_data
    if _SECTION_MAP_PATH.exists():
        try:
            with open(_SECTION_MAP_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # Inject old_act key into each mapping row for reference
            if isinstance(raw, dict):
                for act_name, mappings in raw.items():
                    if isinstance(mappings, list):
                        for m in mappings:
                            if isinstance(m, dict):
                                m.setdefault("old_act", act_name)
                _section_map_data = raw
            else:
                _section_map_data = {}
            total = sum(len(v) for v in _section_map_data.values() if isinstance(v, list))
            logger.info("[Comparator] section_mapping.json: %d mappings loaded", total)
        except Exception as exc:
            logger.warning("[Comparator] Failed to load section_mapping.json: %s", exc)
            _section_map_data = {}
    else:
        logger.warning("[Comparator] section_mapping.json not found at %s", _SECTION_MAP_PATH)
        _section_map_data = {}
    return _section_map_data


# ===========================================================================
# FIX 3: Extract section numbers from free text (step description)
# ===========================================================================

_SECTION_RE = re.compile(
    r'\bSections?\s+(\d+(?:\s*(?:and|&|,)\s*\d+)*)(?:\([^)]*\))?'
    r'|\bRule\s+(\d+[A-Z]?)',
    re.IGNORECASE,
)


def _extract_sections_from_text(text: str) -> list[str]:
    """
    Extract section/rule references from free text, handling:
      - Singular: "Section 4"  → ["Section 4"]
      - Plural:   "Sections 4 and 5" → ["Section 4 and 5", "Section 4", "Section 5"]
      - Compound: "Section 4 and 5"  → ["Section 4 and 5", "Section 4", "Section 5"]

    Produces both compound and individual forms so Pass 1 of
    _find_section_mappings can match either "Section 4 and 5" (stored as a
    compound key in the JSON) or "Section 4" individually.
    """
    results: list[str] = []
    for m in _SECTION_RE.finditer(text):
        numbers_str = m.group(1) or m.group(2) or ""
        nums = re.findall(r'\d+', numbers_str)
        if not nums:
            continue
        if len(nums) == 1:
            results.append(f"Section {nums[0]}")
        else:
            # Add compound form ("Section 4 and 5") AND each individual form
            results.append("Section " + " and ".join(nums))
            for n in nums:
                results.append(f"Section {n}")
    return list(dict.fromkeys(results))  # dedupe preserving order


# ===========================================================================
# FIX 1: Act name detection for scoped section mapping lookup
# ===========================================================================

# Maps query keywords → section_mapping.json top-level keys (old act names)
_ACT_NAME_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'equal\s+remuneration', re.I),
     "Equal Remuneration Act, 1976"),
    (re.compile(r'minimum\s+wages', re.I),
     "Minimum Wages Act, 1948"),
    (re.compile(r'payment\s+of\s+wages', re.I),
     "Payment of Wages Act, 1936"),
    (re.compile(r'payment\s+of\s+bonus|bonus\s+act', re.I),
     "Payment of Bonus Act, 1965"),
    (re.compile(r"provident\s+fund|epf|employees['\s]+provident", re.I),
     "Employees' Provident Funds and Miscellaneous Provisions Act, 1952"),
    (re.compile(r'industrial\s+disputes', re.I),
     "Industrial Disputes Act, 1947"),
    (re.compile(r'trade\s+union', re.I),
     "Trade Unions Act, 1926"),
    (re.compile(r'standing\s+orders|industrial\s+employment', re.I),
     "Industrial Employment (Standing Orders) Act, 1946"),
    (re.compile(r'factories\s+act|factory', re.I),
     "Factories Act, 1948"),
    (re.compile(r'maternity\s+benefit', re.I),
     "Maternity Benefit Act, 1961"),
    (re.compile(r'gratuity', re.I),
     "Payment of Gratuity Act, 1972"),
    (re.compile(r"esi|employees['\s]+state\s+insurance", re.I),
     "Employees' State Insurance Act, 1948"),
    (re.compile(r"workmen['\s]+compensation|employee['\s]s?\s+compensation", re.I),
     "Employee's Compensation Act, 1923"),
]


def _detect_act_name(query_text: str) -> str | None:
    """
    Returns the section_mapping.json top-level key matching the old act
    mentioned in the query. Returns None if no act is detected.
    """
    for pattern, act_key in _ACT_NAME_PATTERNS:
        if pattern.search(query_text):
            return act_key
    return None


# ===========================================================================
# Lookup helpers
# ===========================================================================

def _find_repeal_entry(query_text: str) -> list[dict]:
    """
    Find repeal entries relevant to the query.
    Matches on code_name and repealed_acts using substring and word-level checks.
    """
    entries  = _load_repeal()
    q_lower  = query_text.lower()
    matches: list[dict] = []

    for entry in entries:
        code_name = (entry.get("code_name") or "").lower()
        repealed  = [r.lower() for r in (entry.get("repealed_acts") or [])]

        if (
            (code_name and code_name in q_lower)
            or any(ra in q_lower for ra in repealed if ra)
            or any(word in q_lower for word in code_name.split() if len(word) > 4)
            or any(
                word in q_lower
                for ra in repealed
                for word in ra.split()
                if len(word) > 4
            )
        ):
            matches.append(entry)

    return matches[:3]


def _find_section_mappings(
    query_text: str,
    old_sections: list[str],
    detected_act: str | None = None,
) -> list[dict]:
    """
    Find section mappings for old act sections referenced in the query.

    FIX 1: Accepts detected_act to scope Pass 2 to a single act's mappings,
    preventing cross-act token pollution.

    FIX 3: old_sections now also includes sections extracted from the step
    description text (not just from Qdrant chunks), so Pass 1 works even
    when Qdrant returns 0 results.

    Two-pass strategy:
      Pass 1 — exact/substring match on explicit old_section values.
      Pass 2 — free-text token match, scoped to detected_act if present.
    """
    section_map = _load_section_map()
    q_lower     = query_text.lower()
    results: list[dict] = []
    seen: set[str] = set()

    def _add(mapping: dict) -> None:
        key = f"{mapping.get('old_act','')}__{mapping.get('old_section','')}__{mapping.get('new_section','')}"
        if key not in seen:
            seen.add(key)
            results.append(mapping)

    # ── Pass 1: explicit old-section number matching ──────────────────────
    # Scope to detected_act if known; else search all acts.
    act_keys = [detected_act] if (detected_act and detected_act in section_map) \
               else list(section_map.keys())

    for act_key in act_keys:
        act_mappings = section_map.get(act_key, [])
        for mapping in act_mappings:
            old_sec = (mapping.get("old_section") or "").lower()
            for sec in old_sections:
                sec_l = sec.lower()
                # Match if either is a substring of the other
                if sec_l in old_sec or old_sec in sec_l:
                    _add(mapping)

    # ── Pass 2: free-text token match ─────────────────────────────────────
    # FIX 1: If act is detected, only search that act's mappings.
    # This prevents tokens like "section", "wages", "4", "5" from matching
    # entries from completely different acts.
    if len(results) < 5:
        search_keys = [detected_act] if (detected_act and detected_act in section_map) \
                      else list(section_map.keys())

        for act_key in search_keys:
            act_mappings = section_map.get(act_key, [])
            for mapping in act_mappings:
                old_sec  = (mapping.get("old_section") or "").lower()
                new_code = (mapping.get("new_code") or "").lower()
                desc     = (mapping.get("description") or "").lower()
                combined = f"{old_sec} {new_code} {desc}"
                # FIX: threshold 3 chars, but EXCLUDE ultra-common words that
                # cause cross-act pollution ("section", "code", "act", "the")
                _STOP_WORDS = {"section", "rule", "code", "act", "the", "and",
                               "of", "for", "to", "in", "or", "a", "an"}
                tokens = [
                    w for w in combined.split()
                    if len(w) >= 3 and w not in _STOP_WORDS
                ]
                if any(tok in q_lower for tok in tokens):
                    _add(mapping)
            if len(results) >= 8:
                break

    return results[:8]


# ===========================================================================
# Formatters
# ===========================================================================

def _format_repeal_block(entries: list[dict]) -> str:
    """Format repeal entries into a readable block for the LLM prompt."""
    if not entries:
        return "(No repeal/savings clause data found for this query)"

    lines: list[str] = []
    for entry in entries:
        code    = entry.get("code_name", "Unknown Code")
        acts    = entry.get("repealed_acts", [])
        raw     = entry.get("raw_repeal_text", "")
        trans   = entry.get("transitional_rules", {}) or {}
        past    = trans.get("past_liabilities_saved", False)
        saved   = trans.get("general_actions_saved", False)
        exemp   = trans.get("exemptions_continued", False)
        special = trans.get("special_exceptions", []) or []

        lines.append(f"CODE: {code}")
        if acts:
            lines.append(f"  Repeals: {', '.join(acts[:5])}")
        if raw:
            lines.append(f"  Savings text: {raw[:400]}")
        lines.append(
            f"  Past liabilities saved: {past} | "
            f"Actions saved: {saved} | "
            f"Exemptions continued: {exemp}"
        )
        for sp in special[:2]:
            lines.append(
                f"  Special: {sp.get('scheme_name', '')} — "
                f"{sp.get('condition', '')[:200]}"
            )
        lines.append("")

    return "\n".join(lines)


def _format_section_map_block(mappings: list[dict]) -> str:
    """Format section mappings into a clear table for the LLM."""
    if not mappings:
        return "(No section mapping found for this query)"

    lines = ["SECTION MAPPINGS (old act → new code):"]
    for m in mappings:
        old_act    = m.get("old_act", "")
        act_prefix = f"[{old_act}] " if old_act else ""
        lines.append(
            f"  {act_prefix}{m.get('old_section', '')} "
            f"→ {m.get('new_code', '')} {m.get('new_section', '')}\n"
            f"     ({m.get('description', '')})"
        )
    return "\n".join(lines)


def _format_comparator_chunk(chunk: dict) -> str:
    """Formats a single comparator_labour_codes payload into a structured text block."""
    rtd  = chunk.get("raw_text_data") or {}
    tags = chunk.get("llm_enriched_tags") or {}
    nums = tags.get("numerical_triggers") or {}

    code_name    = chunk.get("_code_name") or chunk.get("document_context", {}).get("code_name", "")
    section      = chunk.get("_relevant_section") or rtd.get("relevant_section", "")
    title        = rtd.get("provision_title", "")
    old_text     = rtd.get("provision_text", "")[:500]
    new_text     = rtd.get("new_or_revision_text", "")[:500]
    impact       = rtd.get("impacted_parties_text", "")[:300]
    change_nat   = chunk.get("_change_nature") or tags.get("change_nature", "")
    is_new       = (
        chunk.get("_is_new")
        if chunk.get("_is_new") is not None
        else tags.get("is_new_provision")
    )
    stakeholders = chunk.get("_stakeholders") or tags.get("target_stakeholders") or []
    obligations  = tags.get("key_obligations") or []

    num_parts: list[str] = []
    for label, val in [
        ("Headcount threshold",         nums.get("headcount_trigger")),
        ("Wage threshold (₹)",          nums.get("wage_threshold_inr")),
        ("First offence penalty (₹)",   nums.get("penalty_first_inr")),
        ("Repeat offence penalty (₹)",  nums.get("penalty_repeat_inr")),
        ("Limitation period (years)",   nums.get("years_limitation")),
        ("Timeline (days)",             nums.get("days_timeline")),
    ]:
        if val is not None:
            num_parts.append(f"    {label}: {val}")

    lines = [
        f"[{code_name} — {section}]",
        f"Provision: {title}",
        f"Change type: {change_nat} | New provision: {is_new}",
        f"Current text: {old_text}",
        f"What changed: {new_text}",
    ]
    if impact:
        lines.append(f"Impact: {impact}")
    if stakeholders:
        lines.append(f"Affected stakeholders: {', '.join(stakeholders)}")
    if obligations:
        lines.append(f"Key obligations: {', '.join(obligations)}")
    if num_parts:
        lines.append("Numerical thresholds:")
        lines.extend(num_parts)

    return "\n".join(lines)


# ===========================================================================
# Qdrant client + encoder (lazy singletons)
# ===========================================================================

_qdrant:  QdrantClient | None = None
_encoder = None


def _get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(
            url=settings.QDRANT_CLUSTER_URL,
            api_key=settings.QDRANT_API_KEY,
        )
    return _qdrant


def _encode(text: str) -> list[float]:
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(
            settings.EMBED_MODEL_NAME, trust_remote_code=True
        )
    return _encoder.encode(
        "search_query: " + text, normalize_embeddings=True
    ).tolist()


# ===========================================================================
# Qdrant metadata filter builder
# ===========================================================================

def _build_qdrant_filter(filter_hints: dict) -> Filter | None:
    if not filter_hints:
        return None

    must_conditions = []

    stakeholders = filter_hints.get("stakeholders") or []
    if stakeholders:
        must_conditions.append(
            FieldCondition(
                key="llm_enriched_tags.target_stakeholders",
                match=MatchAny(any=stakeholders),
            )
        )

    change_nature = filter_hints.get("change_nature") or ""
    if change_nature:
        must_conditions.append(
            FieldCondition(
                key="_change_nature",
                match=MatchValue(value=change_nature),
            )
        )

    if not must_conditions:
        return None

    return Filter(must=must_conditions)


# ===========================================================================
# Qdrant hybrid search
# ===========================================================================

def _search_comparator_db(
    search_query: str,
    filter_hints: dict | None = None,
) -> list[dict]:
    """
    RRF hybrid search on comparator_labour_codes.
    Falls back gracefully: filtered → unfiltered → dense-only.
    """
    client = _get_qdrant()
    vec    = _encode(search_query)
    qdrant_filter = _build_qdrant_filter(filter_hints or {})

    def _run_rrf(qfilter: Filter | None) -> list[dict]:
        kwargs: dict[str, Any] = dict(
            collection_name=COMPARATOR_COLLECTION,
            prefetch=[
                Prefetch(query=vec, using=DENSE_VEC_NAME,  limit=20),
                Prefetch(query=vec, using=SPARSE_VEC_NAME, limit=20),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=TOP_K,
            with_payload=True,
        )
        if qfilter is not None:
            kwargs["query_filter"] = qfilter
        results = client.query_points(**kwargs).points
        return [
            dict(pt.payload or {}, _score=float(pt.score), _source="comparator")
            for pt in results
        ]

    try:
        chunks = _run_rrf(qdrant_filter)
        if qdrant_filter is not None and len(chunks) < 2:
            logger.info(
                "[Comparator] Filtered search returned %d chunk(s) — retrying without filter",
                len(chunks),
            )
            chunks = _run_rrf(None)
        logger.info("[Comparator] Qdrant RRF: %d chunk(s) returned", len(chunks))
        return chunks

    except Exception as exc:
        logger.warning("[Comparator] RRF search failed (%s) — dense fallback", exc)
        try:
            kwargs_dense: dict[str, Any] = dict(
                collection_name=COMPARATOR_COLLECTION,
                query=vec,
                using=DENSE_VEC_NAME,
                limit=TOP_K,
                with_payload=True,
            )
            results = client.query_points(**kwargs_dense).points
            return [
                dict(pt.payload or {}, _score=float(pt.score), _source="comparator")
                for pt in results
            ]
        except Exception as exc2:
            logger.error("[Comparator] All searches failed: %s", exc2)
            return []


# ===========================================================================
# Evidence chunk builder
# ===========================================================================

def _chunk_to_evidence(chunk: dict) -> EvidenceChunk:
    rtd     = chunk.get("raw_text_data") or {}
    code    = chunk.get("_code_name") or ""
    section = chunk.get("_relevant_section") or rtd.get("relevant_section", "")
    return EvidenceChunk(
        act_name        = code,
        section_number  = section,
        clause_text     = _format_comparator_chunk(chunk),
        relevance_score = float(chunk.get("_score", 0.0)),
        source_chunk_id = chunk.get("chunk_id", f"{code}_{section}"),
    )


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
# FIX 2: Updated system prompt with section-mapping-only guidance
# ===========================================================================

_COMPARATOR_SYSTEM = """
You are a Labour Law Code Comparison Specialist for an Indian Labour Law AI.

You receive three sources of data. Use ALL of them that are relevant:
  A) COMPARISON CHUNKS — provisions from the new Labour Codes vs old acts (from DB)
  B) REPEAL / SAVINGS CLAUSE DATA — which old acts are repealed, what is preserved
  C) SECTION MAPPINGS — which old section maps to which new section

=====================================================================
SECTION-MAPPING-ONLY QUERIES (HIGHEST PRIORITY RULE):
If Section A (COMPARISON CHUNKS) shows "(No comparison chunks retrieved)"
but Section C (SECTION MAPPINGS) contains data, you MUST:
  1. Answer ENTIRELY from the section mapping table.
  2. For each mapping row: state the old act, old section, new code, new section,
     and the description of what that provision covers.
  3. Do NOT say "no data found". The section mapping IS the data.
  4. Format: "Old: [Act] [Section] → New: [Code] [Section] ([Description])"
  5. If repeal data is present and relevant, add a brief savings clause note.
  6. End with the practical takeaway.
=====================================================================

For queries WITH comparison chunks, use this format:

WHAT THE OLD LAW SAID:
  [Cite the old act and section. Quote the operative text from provision_text.]

WHAT THE NEW CODE SAYS:
  [Cite the new code and section. Quote new_or_revision_text.]

CHANGE ANALYSIS:
  [change_nature value]. State whether this is a new provision, definition change,
  procedural change, or penalty revision. State numerical thresholds explicitly.

WHO IS AFFECTED:
  [stakeholders + key_obligations]

SAVINGS CLAUSE / TRANSITIONAL RULES:
  [From repeal data: what happens to past rights, pending proceedings,
   existing appointments. State: are past liabilities saved? Exemptions continued?]

SECTION MAPPING:
  [Show old section → new code section with description.]

RULES:
1. Use ONLY the data provided. Never invent provisions.
2. If a source has no data for the query, state "(not applicable)" for that section.
3. Always cite the exact code name and section number.
4. If the new code is not yet notified/in force, say so explicitly.
5. End with a one-sentence practical takeaway for employers/employees.
""".strip()


# ===========================================================================
# LLM synthesis
# ===========================================================================

async def _synthesise(
    step_description: str,
    chunks: list[dict],
    repeal_entries: list[dict],
    section_mappings: list[dict],
    entity_memory: dict,
) -> str:
    """
    Calls the LLM with all three data sources.

    FIX 2: When chunks is empty but section_mappings is non-empty, injects
    a PRIORITY NOTE into the human turn explicitly directing the LLM to answer
    from the section mapping table. This prevents the LLM from producing a
    generic repeal summary or an empty response.
    """
    llm = _get_llm()

    chunks_block = (
        "\n\n---\n\n".join(_format_comparator_chunk(c) for c in chunks)
        if chunks
        else "(No comparison chunks retrieved)"
    )
    repeal_block = _format_repeal_block(repeal_entries)
    map_block    = _format_section_map_block(section_mappings)
    ctx_block    = "\n".join(
        f"- {k}: {v}"
        for k, v in entity_memory.items()
        if v and not k.startswith("_") and k != "any_other"
    )

    # FIX 2: Build priority note for mapping-only queries
    priority_note = ""
    if not chunks and section_mappings:
        priority_note = (
            "\n\n⚠ PRIORITY INSTRUCTION: No Qdrant chunks were retrieved for this query. "
            "The answer MUST be derived entirely from the SECTION MAPPINGS table in source C below. "
            "Do not say 'no data found'. List each mapping row clearly as: "
            "'Old: [Act] [Section] → New: [Code] [Section] ([Description])'. "
            "Then add a brief savings clause note if relevant."
        )

    messages = [
        SystemMessage(content=_COMPARATOR_SYSTEM),
        HumanMessage(content=(
            f"COMPARISON TASK: {step_description}\n\n"
            f"CASE CONTEXT:\n{ctx_block or '(none)'}"
            f"{priority_note}\n\n"
            f"A) COMPARISON CHUNKS FROM DB:\n{chunks_block}\n\n"
            f"B) REPEAL / SAVINGS CLAUSE DATA:\n{repeal_block}\n\n"
            f"C) SECTION MAPPINGS:\n{map_block}\n\n"
            "Write the answer now:"
        )),
    ]

    try:
        response = await llm.ainvoke(messages)
        return response.content.strip()
    except Exception as exc:
        logger.error("[Comparator] LLM synthesis failed: %s", exc)
        # FIX 2: Even on LLM failure, return the raw mapping data so the user
        # gets something useful instead of a blank response.
        if section_mappings:
            return (
                f"Section mapping results for your query:\n\n"
                + map_block
                + (f"\n\nSavings clause:\n{repeal_block}" if repeal_entries else "")
            )
        return f"Comparison could not be generated.\n\nRaw data:\n{chunks_block}"


# ===========================================================================
# Helper: clean LLM output
# ===========================================================================

_CLEANUP_MARKERS = ["### RULES:", "RULES:", "---\nRULES"]


def _clean_llm_output(text: str) -> str:
    for marker in _CLEANUP_MARKERS:
        text = text.split(marker)[0]
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ===========================================================================
# Helper: extract filter hints from plan step
# ===========================================================================

def _extract_filter_hints(step: dict) -> dict:
    return step.get("filter_hints") or {}


# ===========================================================================
# LangGraph node
# ===========================================================================

async def comparator_node(state: GraphState) -> dict[str, Any]:
    """
    LangGraph node: Comparator Agent.

    Execution order:
    1. Extract filter hints from plan step
    2. FIX 3: Extract old section numbers from step description text itself
    3. Detect old act name from query for scoped mapping lookup (FIX 1)
    4. Qdrant hybrid search with optional metadata filter
    5. Collect old sections from retrieved chunks + GraphState evidence
    6. repeal.json lookup
    7. section_mapping.json lookup — act-scoped (FIX 1)
    8. FIX 2: LLM synthesis with priority note when chunks=0, mappings>0
    9. Package as evidence + return final_response
    """
    idx           = state["current_step_index"]
    steps         = list(state["plan_steps"])
    entity_memory = dict(state.get("entity_memory") or {})
    existing_ev   = list(state.get("evidence") or [])
    messages      = list(state.get("messages") or [])

    if idx >= len(steps):
        logger.warning("[Comparator] step index %d out of range (%d steps)", idx, len(steps))
        return {"current_step_index": idx + 1}

    step = steps[idx]
    steps[idx] = {**step, "status": "in_progress"}

    messages = messages + [
        ChatMessage(
            role="agent_thought",
            content=f"Comparing old and new laws for:\n{step['description']}",
            agent_label="Comparator",
        )
    ]

    try:
        # ── 1. Filter hints ──────────────────────────────────────────────
        filter_hints = _extract_filter_hints(step)

        # ── 2. FIX 3: Extract sections from step description text ────────
        description_sections = _extract_sections_from_text(step["description"])
        logger.info("[Comparator] Sections from description: %s", description_sections)

        # ── 3. FIX 1: Detect old act name for scoped lookup ──────────────
        combined_query = step["description"]
        detected_act   = _detect_act_name(combined_query)
        if detected_act:
            logger.info("[Comparator] Detected act for scoped mapping: %s", detected_act)

        # ── 4. Qdrant hybrid search ──────────────────────────────────────
        raw_chunks = _search_comparator_db(
            search_query=step["description"],
            filter_hints=filter_hints,
        )
        new_evidence = [_chunk_to_evidence(c) for c in raw_chunks]

        # ── 5. Collect old sections from all sources ─────────────────────
        old_sections: list[str] = list(description_sections)  # FIX 3: seed from text

        for chunk in raw_chunks:
            rtd = chunk.get("raw_text_data") or {}
            sec = (
                rtd.get("relevant_section")
                or chunk.get("_relevant_section")
                or ""
            )
            if sec and sec not in old_sections:
                old_sections.append(sec)

        for ev in existing_ev:
            sn = ev["section_number"]
            if sn and not sn.startswith("[") and sn not in old_sections:
                old_sections.append(sn)

        # ── 6. repeal.json lookup ────────────────────────────────────────
        repeal_entries = _find_repeal_entry(combined_query)

        # ── 7. FIX 1: Act-scoped section_mapping.json lookup ─────────────
        section_mappings = _find_section_mappings(
            query_text   = combined_query,
            old_sections = old_sections,
            detected_act = detected_act,
        )

        messages = messages + [
            ChatMessage(
                role="agent_thought",
                content=(
                    f"Retrieved: {len(raw_chunks)} comparison chunk(s), "
                    f"{len(repeal_entries)} repeal entrie(s), "
                    f"{len(section_mappings)} section mapping(s)"
                    + (f" [act-scoped: {detected_act}]" if detected_act else "")
                ),
                agent_label="Comparator",
            )
        ]

        # ── 8. FIX 2: LLM synthesis with priority note ───────────────────
        raw_comparison = await _synthesise(
            step_description = step["description"],
            chunks           = raw_chunks,
            repeal_entries   = repeal_entries,
            section_mappings = section_mappings,
            entity_memory    = entity_memory,
        )
        clean_comparison = _clean_llm_output(raw_comparison)

        # Package as EvidenceChunk for Reviewer
        comparator_evidence: EvidenceChunk = {
            "act_name":        "Comparative Labour Law",
            "section_number":  "Comparison Output",
            "clause_text":     clean_comparison,
            "relevance_score": 1.0,
            "source_chunk_id": "comparator_agent",
        }

        updated_evidence = existing_ev + new_evidence + [comparator_evidence]

        result_summary = (
            f"{len(raw_chunks)} provision(s) compared"
            + (", savings clause found" if repeal_entries else "")
            + (
                f", {len(section_mappings)} section mapping(s)"
                if section_mappings
                else ""
            )
        )
        steps[idx] = {**steps[idx], "status": "complete", "result_summary": result_summary}

        messages = messages + [
            ChatMessage(
                role="agent_thought",
                content="Comparison generated. Passing to Reviewer.",
                agent_label="Comparator",
            )
        ]

        return {
            "plan_steps":         steps,
            "current_step_index": idx + 1,
            "evidence":           updated_evidence,
            "final_response":     clean_comparison,
            "is_complete":        True,
            "messages":           messages,
        }

    except Exception as exc:
        logger.exception("[Comparator] Step %d failed: %s", idx, exc)
        steps[idx] = {**steps[idx], "status": "failed", "result_summary": str(exc)}
        return {
            "plan_steps":         steps,
            "current_step_index": idx + 1,
            "messages": messages + [
                ChatMessage(
                    role="agent_thought",
                    content=f"Comparator failed: {exc}",
                    agent_label="Comparator",
                )
            ],
            "error": f"Comparator error: {exc}",
        }