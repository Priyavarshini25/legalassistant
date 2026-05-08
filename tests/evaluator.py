"""
tests/evaluator.py — Production RAG Evaluation Suite
======================================================
7 metrics that together give a complete picture of system quality:

  Metric 1  Context Recall        Did retrieval surface the right sections?
  Metric 2  Context Precision     Are retrieved chunks relevant (not noise)?
  Metric 3  Faithfulness          Does response cite ONLY retrieved evidence?
  Metric 4  Answer Relevance      Does response address what was asked?
  Metric 5  Answer Correctness    Does legal conclusion match ground truth?
  Metric 6  CRAG Efficiency       Fraction of chunks that passed CRAG filter
  Metric 7  Reviewer Approval     Did adversarial reviewer approve first try?

All LLM-based metrics (1-5) run concurrently via asyncio.gather.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EvalResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    """All scores for one test case. Numeric scores are 0.0–1.0."""
    query:                      str   = ""
    context_recall:             float = 0.0
    context_precision:          float = 0.0
    faithfulness:               float = 0.0
    answer_relevance:           float = 0.0
    answer_correctness:         float = 0.0
    crag_efficiency:            float = 0.0
    reviewer_approved:          bool  = False
    reviewer_attempts:          int   = 0
    retrieval_attempts:         int   = 0
    evidence_count:             int   = 0
    raw_chunks_count:           int   = 0
    has_reference_answer:       bool  = False
    latency_seconds:            float = 0.0
    context_recall_reason:      str   = ""
    context_precision_reason:   str   = ""
    faithfulness_reason:        str   = ""
    answer_relevance_reason:    str   = ""
    answer_correctness_reason:  str   = ""

    def composite_score(self) -> float:
        """
        Weighted composite score.
        Answer Correctness has the highest weight (35%) since it measures
        legal accuracy — the ultimate goal of the system.
        When no reference answer exists, weights are redistributed equally.
        """
        if self.has_reference_answer:
            weights = {
                "context_recall":    0.15,
                "context_precision": 0.15,
                "faithfulness":      0.20,
                "answer_relevance":  0.15,
                "answer_correctness":0.35,
            }
        else:
            weights = {
                "context_recall":    0.25,
                "context_precision": 0.25,
                "faithfulness":      0.25,
                "answer_relevance":  0.25,
            }
        return round(
            sum(getattr(self, k) * w for k, w in weights.items()), 3
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["composite_score"] = self.composite_score()
        return d

    def summary_line(self) -> str:
        return (
            f"Recall={self.context_recall:.2f} | "
            f"Precision={self.context_precision:.2f} | "
            f"Faith={self.faithfulness:.2f} | "
            f"Relevance={self.answer_relevance:.2f} | "
            f"Correctness={self.answer_correctness:.2f} | "
            f"CRAG={self.crag_efficiency:.2f} | "
            f"Reviewer={'✓' if self.reviewer_approved else '✗'} | "
            f"Composite={self.composite_score():.2f}"
        )


# ---------------------------------------------------------------------------
# RAGEvaluator
# ---------------------------------------------------------------------------

class RAGEvaluator:
    """
    Evaluates a completed GraphState dict against 7 quality metrics.
    Uses the same local qwen2.5 LLM — no external API needed.
    """

    def __init__(
        self,
        model_name: str = "qwen2.5",
        ollama_url: str = "http://localhost:11434",
    ):
        self.judge_llm = ChatOllama(
            model=model_name,
            base_url=ollama_url,
            temperature=0,
            format="json",
        )
        logger.info("[Evaluator] Judge: %s @ %s", model_name, ollama_url)

    # =========================================================================
    # Public entry point
    # =========================================================================

    async def evaluate_pipeline(self, state: dict[str, Any]) -> EvalResult:
        """
        Evaluate a completed GraphState. Returns an EvalResult with all scores.

        Required state keys:
          raw_query, final_response, evidence

        Optional state keys (for richer metrics):
          resolved_query, reference_answer, raw_retrieved_chunks,
          case_judgements, reviewer_critique, review_attempts,
          retrieval_attempts
        """
        t0 = time.perf_counter()

        query            = state.get("raw_query", "")
        resolved_query   = state.get("resolved_query") or query
        final_response   = state.get("final_response") or ""
        evidence         = state.get("evidence") or []
        raw_chunks       = state.get("raw_retrieved_chunks") or []
        case_judgements  = state.get("case_judgements") or []
        reference_answer = state.get("reference_answer", "")
        reviewer_critique= state.get("reviewer_critique")
        review_attempts  = state.get("review_attempts", 0)
        ret_attempts     = state.get("retrieval_attempts", 0)

        evidence_text = _format_evidence(evidence, case_judgements)

        result = EvalResult(
            query                = query,
            evidence_count       = len(evidence),
            raw_chunks_count     = len(raw_chunks),
            has_reference_answer = bool(reference_answer),
            reviewer_approved    = reviewer_critique is None and bool(final_response),
            reviewer_attempts    = review_attempts,
            retrieval_attempts   = ret_attempts,
        )

        # ── Run LLM metrics concurrently ─────────────────────────────────
        tasks = [
            self._calc_context_recall(resolved_query, evidence_text, reference_answer),
            self._calc_context_precision(resolved_query, evidence_text),
            self._calc_faithfulness(final_response, evidence_text),
            self._calc_answer_relevance(query, final_response),
        ]
        scores = await asyncio.gather(*tasks, return_exceptions=True)

        def _unpack(r) -> tuple[float, str]:
            if isinstance(r, Exception):
                logger.warning("[Evaluator] Metric error: %s", r)
                return 0.0, str(r)
            return r

        result.context_recall,    result.context_recall_reason    = _unpack(scores[0])
        result.context_precision, result.context_precision_reason = _unpack(scores[1])
        result.faithfulness,      result.faithfulness_reason      = _unpack(scores[2])
        result.answer_relevance,  result.answer_relevance_reason  = _unpack(scores[3])

        # ── Answer Correctness — needs reference_answer ───────────────────
        if reference_answer:
            score, reason = await self._calc_answer_correctness(
                query, final_response, reference_answer
            )
            result.answer_correctness        = score
            result.answer_correctness_reason = reason

        # ── CRAG Efficiency — deterministic ───────────────────────────────
        result.crag_efficiency = _calc_crag_efficiency(evidence, raw_chunks)

        result.latency_seconds = round(time.perf_counter() - t0, 2)
        return result

    # =========================================================================
    # Metric 1 — Context Recall
    # =========================================================================

    async def _calc_context_recall(
        self, query: str, evidence_text: str, reference_answer: str
    ) -> tuple[float, str]:
        """
        Did retrieval surface the sections needed to answer the query?
        When reference_answer is available, checks coverage against ground truth.
        Otherwise checks coverage against the query itself.
        """
        if not evidence_text:
            return 0.0, "No evidence retrieved"

        target = reference_answer if reference_answer else query

        resp = await self.judge_llm.ainvoke([
            SystemMessage(content="""You are evaluating an Indian Labour Law RAG system.

TASK: Determine what fraction of key legal facts in the TARGET are
supported by the RETRIEVED EVIDENCE.

  1.0 — All key sections/penalties/rights in TARGET are in evidence
  0.75 — Most key facts covered, one minor gap
  0.5  — About half the key facts covered
  0.25 — Evidence is tangentially related but misses main facts
  0.0  — Evidence is completely irrelevant to TARGET

Output ONLY valid JSON: {"score": 0.0, "reason": "brief explanation"}"""),
            HumanMessage(content=(
                f"TARGET (what we needed to find):\n{target}\n\n"
                f"RETRIEVED EVIDENCE:\n{evidence_text}"
            )),
        ])
        return _parse_score(resp.content)

    # =========================================================================
    # Metric 2 — Context Precision
    # =========================================================================

    async def _calc_context_precision(
        self, query: str, evidence_text: str
    ) -> tuple[float, str]:
        """
        What fraction of retrieved chunks are actually relevant to the query?
        Penalises noise — irrelevant sections bloating the context window.
        """
        if not evidence_text:
            return 0.0, "No evidence retrieved"

        resp = await self.judge_llm.ainvoke([
            SystemMessage(content="""You are evaluating an Indian Labour Law RAG system.

TASK: What fraction of the RETRIEVED EVIDENCE is genuinely useful
for answering the QUERY?

  1.0 — All chunks directly address the query's legal issue
  0.75 — Mostly relevant, 1-2 tangential chunks
  0.5  — Mixed: about half relevant, half noise
  0.25 — Mostly noise, only a fraction is useful
  0.0  — None of the chunks are relevant to the query

Output ONLY valid JSON: {"score": 0.0, "reason": "which chunks are noise"}"""),
            HumanMessage(content=(
                f"QUERY:\n{query}\n\n"
                f"RETRIEVED EVIDENCE:\n{evidence_text}"
            )),
        ])
        return _parse_score(resp.content)

    # =========================================================================
    # Metric 3 — Faithfulness
    # =========================================================================

    async def _calc_faithfulness(
        self, final_response: str, evidence_text: str
    ) -> tuple[float, str]:
        """
        Anti-hallucination metric.
        Does the response cite ONLY sections present in evidence?
        1.0 = every legal claim is grounded. 0.0 = response invents law.
        """
        if not final_response:
            return 0.0, "No final response"
        if not evidence_text:
            return 0.0, "No evidence to check against"

        # Fast pre-check: regex-extract citations and cross-reference
        cited_secs = _extract_citations(final_response)
        ev_secs    = _extract_citations(evidence_text)
        if cited_secs and ev_secs:
            hallucinated = [c for c in cited_secs if not _section_overlaps(c, ev_secs)]
            if hallucinated:
                pre_score = max(0.0, 1.0 - len(hallucinated) / max(len(cited_secs), 1))
                return pre_score, f"Possibly hallucinated sections: {hallucinated}"

        # LLM deep check for non-section claims
        resp = await self.judge_llm.ainvoke([
            SystemMessage(content="""You are evaluating an Indian Labour Law AI for hallucinations.

TASK: Can every legal claim, section number, and penalty amount in the
AI RESPONSE be directly supported by the RETRIEVED EVIDENCE?

  1.0 — Every legal claim is grounded in evidence
  0.75 — One minor unsupported claim (slightly wrong penalty amount)
  0.5  — One significant unsupported section or fabricated penalty
  0.25 — Multiple fabricated legal claims
  0.0  — Response invents major sections/penalties absent from evidence

Output ONLY valid JSON: {"score": 0.0, "reason": "cite specific hallucination if any"}"""),
            HumanMessage(content=(
                f"RETRIEVED EVIDENCE:\n{evidence_text}\n\n"
                f"AI RESPONSE:\n{final_response}"
            )),
        ])
        return _parse_score(resp.content)

    # =========================================================================
    # Metric 4 — Answer Relevance
    # =========================================================================

    async def _calc_answer_relevance(
        self, query: str, final_response: str
    ) -> tuple[float, str]:
        """
        Does the final response address what the user actually asked?
        A faithful but off-topic response still scores low here.
        """
        if not final_response:
            return 0.0, "No final response"

        resp = await self.judge_llm.ainvoke([
            SystemMessage(content="""You are evaluating an Indian Labour Law AI assistant.

TASK: How well does the AI RESPONSE address the USER QUERY?

  1.0 — Response fully addresses the query with specific legal guidance
  0.75 — Mostly addresses the query with minor gaps
  0.5  — Partially relevant but misses key aspects of the question
  0.25 — Tangentially related but doesn't answer the question
  0.0  — Completely fails to address the query

Output ONLY valid JSON: {"score": 0.0, "reason": "brief explanation"}"""),
            HumanMessage(content=(
                f"USER QUERY:\n{query}\n\n"
                f"AI RESPONSE:\n{final_response}"
            )),
        ])
        return _parse_score(resp.content)

    # =========================================================================
    # Metric 5 — Answer Correctness (Ground Truth)
    # =========================================================================

    async def _calc_answer_correctness(
        self, query: str, final_response: str, reference_answer: str
    ) -> tuple[float, str]:
        """
        Does the AI's legal conclusion match the ground truth?
        This is the PRIMARY legal accuracy metric for the project report.

        Judge focuses on:
          - Same legal conclusion
          - Correct section numbers (per ground truth)
          - Correct penalty / benefit amounts
          - Correct Act cited
        """
        if not final_response or not reference_answer:
            return 0.0, "Missing response or reference"

        resp = await self.judge_llm.ainvoke([
            SystemMessage(content="""You are a Senior Legal Partner grading a junior AI assistant.

Compare the AI RESPONSE to the GROUND TRUTH ANSWER.
Focus ONLY on factual and legal accuracy — ignore tone or formatting.

  1.0 — Perfect: same conclusion, same sections, same amounts, correct Act
  0.75 — Correct conclusion, minor difference in section number or amount
  0.5  — Partially correct: right Act, wrong section or incomplete answer
  0.25 — Related topic but wrong legal conclusion
  0.0  — Completely wrong or contradicts the Ground Truth

Output ONLY valid JSON: {"score": 0.0, "reason": "cite specific discrepancies"}"""),
            HumanMessage(content=(
                f"USER QUERY:\n{query}\n\n"
                f"GROUND TRUTH ANSWER:\n{reference_answer}\n\n"
                f"AI RESPONSE:\n{final_response}"
            )),
        ])
        return _parse_score(resp.content)


# ===========================================================================
# Metric 6 — CRAG Efficiency (deterministic)
# ===========================================================================

def _calc_crag_efficiency(evidence: list, raw_chunks: list) -> float:
    """
    Ratio of chunks accepted by CRAG vs total retrieved.
    Requires raw_retrieved_chunks to be tracked in GraphState.
    Returns 1.0 (neutral) if raw_chunks not tracked.
    """
    if not raw_chunks:
        return 1.0
    if not evidence:
        return 0.0
    return round(min(1.0, len(evidence) / max(len(raw_chunks), 1)), 3)


# ===========================================================================
# Shared helpers
# ===========================================================================

_SECTION_RE = re.compile(
    r"\b(?:section|sec\.?|§|article|rule|s\.)\s*(\d+[A-Za-z]?(?:\([a-z\d]+\))*)",
    re.IGNORECASE,
)


def _extract_citations(text: str) -> list[str]:
    return list({m.group(1).upper() for m in _SECTION_RE.finditer(text)})


def _section_overlaps(cited: str, ev_secs: list[str]) -> bool:
    cited_n = re.sub(r"\s+", "", cited).upper()
    for ev in ev_secs:
        ev_n = re.sub(r"\s+", "", ev).upper()
        if cited_n in ev_n or ev_n in cited_n:
            return True
    return False


def _format_evidence(evidence: list, case_judgements: list) -> str:
    lines = []
    for ev in (evidence or [])[:8]:
        act  = ev.get("act_name", "?")
        sec  = ev.get("section_number", "?")
        psum = ev.get("plain_english_summary") or ""
        text = ev.get("extracted_clause_text", "")[:300]
        lines.append(f"[{act}] §{sec}: {psum or text}")
    for j in (case_judgements or [])[:3]:
        lines.append(
            f"[{j.get('case_name','?')} ({j.get('year','?')}, "
            f"{j.get('court_tier','?')})]: "
            f"{j.get('principle_laid_down','')[:200]}"
        )
    return "\n".join(lines) if lines else "No evidence retrieved."


def _parse_score(raw: str) -> tuple[float, str]:
    text = raw.strip()
    for fence in ["```json", "```"]:
        text = text.removeprefix(fence).removesuffix(fence).strip()
    try:
        data   = json.loads(text)
        score  = max(0.0, min(1.0, float(data.get("score", 0.0))))
        reason = str(data.get("reason", ""))
        return score, reason
    except Exception as e:
        logger.warning("[Evaluator] Parse error: %s | raw=%r", e, raw[:80])
        return 0.0, f"parse error: {e}"