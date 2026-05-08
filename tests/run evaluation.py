"""
tests/run_evaluations.py — Offline Evaluation Runner
======================================================
Runs the full evaluation suite against the golden dataset.
Does NOT require the FastAPI server to be running.
Invokes the LangGraph pipeline directly.

Usage
-----
  # Full run against all 20 test cases:
  python -m tests.run_evaluations

  # Run a subset (first 5 only):
  python -m tests.run_evaluations --limit 5

  # Run specific category:
  python -m tests.run_evaluations --category "EPF"

  # Skip LangGraph (evaluate pre-computed responses from a JSON file):
  python -m tests.run_evaluations --responses my_responses.json

  # Output formats: console table + CSV + JSON
  Results saved to: eval_results/run_<timestamp>/

How it works
------------
  For each test case in golden_dataset/test_cases.json:
  1. Build a minimal GraphState with the test query
  2. Run compiled_graph.ainvoke() to get the full final state
  3. Attach reference_answer and raw_retrieved_chunks to the state
  4. Call RAGEvaluator.evaluate_pipeline(state) for all 7 metrics
  5. Print a per-case summary row
  6. After all cases: print aggregate table + save CSV + save JSON

Raw retrieved chunks tracking
------------------------------
The retriever currently does not expose raw_retrieved_chunks in GraphState.
This runner patches the state after the graph run by extracting the
evidence count as a proxy. To get true CRAG efficiency, add this to
retriever.py's return dict:
  "raw_retrieved_chunks": raw_results[:8]
and add `raw_retrieved_chunks: list[dict]` to GraphState.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env before importing anything that needs credentials
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

# ── Import project modules after path setup ──────────────────────────────────
from app.core.config import settings  # noqa: F401 — pushes env vars to os.environ
from app.workflow.state import GraphState, RRFConfig
from tests.evaluator import RAGEvaluator, EvalResult

logging.basicConfig(
    level=logging.WARNING,   # Keep agent noise off — we only want eval output
    format="%(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("run_evaluations")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GOLDEN_DATASET_PATH = PROJECT_ROOT / "golden_dataset" / "test_cases.json"
RESULTS_DIR         = PROJECT_ROOT / "eval_results"

DEFAULT_RRF: RRFConfig = {
    "dense_top_k": 10, "sparse_top_k": 10,
    "rrf_k": 60, "alpha": 0.7, "score_threshold": 0.01,
}

# ANSI colours for console
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


# ---------------------------------------------------------------------------
# Graph runner
# ---------------------------------------------------------------------------

async def run_graph(test_case: dict) -> dict[str, Any]:
    """
    Run compiled_graph.ainvoke() for one test case.
    Returns the completed GraphState dict.
    """
    # Import here (after env vars loaded)
    from app.workflow.graph_builder import compiled_graph

    query = test_case["raw_query"]
    entity_overrides = test_case.get("entity_overrides", {})

    initial_state: GraphState = {
        "session_id":              f"eval-{test_case['id']}",
        "user_id":                 "evaluator",
        "router_decision":         None,
        "fast_path_response":      None,
        "raw_query":               query,
        "resolved_query":          "",
        "entity_memory": {
            "user_name": None, "employer_name": None,
            "establishment_name": None, "user_role": None,
            "date_of_joining": None, "date_of_termination": None,
            "monthly_basic_salary": None, "monthly_da": None,
            "years_of_service": None, "pf_months_unpaid": None,
            "notice_period_days": None, "state_of_employment": None,
            "sub_domain": None, "any_other": {},
            **entity_overrides,
        },
        "plan_steps":              [],
        "current_step_index":      0,
        "parallel_tasks_pending":  [],
        "rrf_config":              DEFAULT_RRF,
        "evidence":                [],
        "case_judgements":         [],
        "compliance_chunks":       [],
        "compliance_notes":        [],
        "retrieval_attempts":      0,
        "last_search_query":       None,
        "gratuity_result":         None,
        "form_template":           None,
        "form_fields_collected":   {},
        "clarification_needed":    [],
        "draft_html":              None,
        "draft_pdf_path":          None,
        "final_response":          None,
        "reviewer_critique":       None,
        "review_attempts":         0,
        "messages":                [],
        "is_complete":             False,
        "error":                   None,
        # raw_retrieved_chunks is populated by retriever if patched
        "raw_retrieved_chunks":    [],
    }

    try:
        result = await compiled_graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": f"eval-{test_case['id']}"}},
        )
        return result
    except Exception as exc:
        logger.error("[Runner] Graph error on %s: %s", test_case["id"], exc)
        return {**initial_state, "error": str(exc)}


# ---------------------------------------------------------------------------
# Single test case evaluation
# ---------------------------------------------------------------------------

async def evaluate_one(
    test_case: dict,
    evaluator: RAGEvaluator,
    pre_computed_response: str | None = None,
) -> EvalResult:
    """
    Run graph (or use pre-computed response) and evaluate all 7 metrics.
    """
    t0 = time.perf_counter()

    if pre_computed_response is not None:
        # Offline mode: skip graph, use provided response
        state = {
            "raw_query":      test_case["raw_query"],
            "final_response": pre_computed_response,
            "evidence":       [],
            "reference_answer": test_case.get("reference_answer", ""),
        }
    else:
        # Run full pipeline
        state = await run_graph(test_case)
        state["reference_answer"] = test_case.get("reference_answer", "")

    result = await evaluator.evaluate_pipeline(state)
    result.latency_seconds = round(time.perf_counter() - t0, 2)
    return result


# ---------------------------------------------------------------------------
# Console display
# ---------------------------------------------------------------------------

def _score_colour(score: float) -> str:
    if score >= 0.75: return GREEN
    if score >= 0.50: return YELLOW
    return RED


def print_case_result(tc: dict, result: EvalResult, idx: int, total: int):
    comp = result.composite_score()
    colour = _score_colour(comp)

    print(f"\n{BOLD}[{idx}/{total}] {tc['id']} — {tc['category']}{RESET}")
    print(f"  Query: {tc['raw_query'][:80]}{'…' if len(tc['raw_query'])>80 else ''}")
    print(f"  {colour}Composite: {comp:.0%}{RESET}  |  "
          f"Recall={result.context_recall:.0%}  "
          f"Precision={result.context_precision:.0%}  "
          f"Faith={result.faithfulness:.0%}  "
          f"Relevance={result.answer_relevance:.0%}  "
          f"Correctness={result.answer_correctness:.0%}")
    print(f"  CRAG={result.crag_efficiency:.0%}  "
          f"Reviewer={'✓' if result.reviewer_approved else '✗'}  "
          f"Evidence={result.evidence_count}  "
          f"Latency={result.latency_seconds}s")

    # Show reasons only for low scores
    if result.faithfulness < 0.6 and result.faithfulness_reason:
        print(f"  {RED}⚠ Faithfulness: {result.faithfulness_reason[:100]}{RESET}")
    if result.answer_correctness < 0.6 and result.answer_correctness_reason:
        print(f"  {RED}⚠ Correctness: {result.answer_correctness_reason[:100]}{RESET}")


def print_aggregate(results: list[EvalResult], total_time: float):
    if not results:
        print("No results.")
        return

    n = len(results)
    metrics = [
        "context_recall", "context_precision", "faithfulness",
        "answer_relevance", "answer_correctness", "crag_efficiency",
    ]

    print(f"\n{BOLD}{'='*70}{RESET}")
    print(f"{BOLD}  EVALUATION SUMMARY — {n} test cases  ({total_time:.1f}s total){RESET}")
    print(f"{BOLD}{'='*70}{RESET}")

    for m in metrics:
        avg = sum(getattr(r, m) for r in results) / n
        colour = _score_colour(avg)
        bar = "█" * int(avg * 20) + "░" * (20 - int(avg * 20))
        label = m.replace("_", " ").title().replace("Crag", "CRAG")
        print(f"  {label:<22} {colour}{bar}{RESET}  {avg:.1%}")

    avg_composite = sum(r.composite_score() for r in results) / n
    colour = _score_colour(avg_composite)
    print(f"\n  {'Composite Score':<22} {colour}{'█'*int(avg_composite*20)}{'░'*(20-int(avg_composite*20))}{RESET}  {colour}{BOLD}{avg_composite:.1%}{RESET}")

    reviewer_rate = sum(1 for r in results if r.reviewer_approved) / n
    print(f"  {'Reviewer Approval':<22} {_score_colour(reviewer_rate)}{reviewer_rate:.0%}{RESET}")

    avg_lat = sum(r.latency_seconds for r in results) / n
    print(f"  {'Avg Latency':<22} {avg_lat:.1f}s / query")
    print(f"{BOLD}{'='*70}{RESET}\n")


# ---------------------------------------------------------------------------
# Report saving
# ---------------------------------------------------------------------------

def save_reports(results: list[EvalResult], test_cases: list[dict], run_dir: Path):
    """Save CSV and JSON reports."""
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── CSV ──────────────────────────────────────────────────────────────
    csv_path = run_dir / "results.csv"
    fieldnames = [
        "id", "category", "query",
        "context_recall", "context_precision", "faithfulness",
        "answer_relevance", "answer_correctness", "crag_efficiency",
        "composite_score", "reviewer_approved", "reviewer_attempts",
        "evidence_count", "latency_seconds",
        "faithfulness_reason", "answer_correctness_reason",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for tc, r in zip(test_cases, results):
            d = r.to_dict()
            d["id"]       = tc["id"]
            d["category"] = tc["category"]
            writer.writerow({k: d.get(k, "") for k in fieldnames})

    # ── JSON ─────────────────────────────────────────────────────────────
    json_path = run_dir / "results.json"
    output = []
    for tc, r in zip(test_cases, results):
        entry = r.to_dict()
        entry["id"]               = tc["id"]
        entry["category"]         = tc["category"]
        entry["reference_answer"] = tc.get("reference_answer", "")
        output.append(entry)

    summary = {
        "run_timestamp":  datetime.now().isoformat(),
        "total_cases":    len(results),
        "avg_composite":  round(sum(r.composite_score() for r in results) / max(len(results),1), 3),
        "avg_faithfulness": round(sum(r.faithfulness for r in results) / max(len(results),1), 3),
        "avg_correctness":  round(sum(r.answer_correctness for r in results) / max(len(results),1), 3),
        "reviewer_approval_rate": round(sum(1 for r in results if r.reviewer_approved) / max(len(results),1), 3),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "cases": output}, f, indent=2, ensure_ascii=False)

    print(f"  CSV  → {csv_path}")
    print(f"  JSON → {json_path}")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description="Vaakil RAG Evaluator")
    parser.add_argument("--limit",    type=int, default=None, help="Run only first N cases")
    parser.add_argument("--category", type=str, default=None, help="Filter by category substring")
    parser.add_argument("--responses", type=str, default=None,
                        help="JSON file with pre-computed responses (skip graph invocation)")
    parser.add_argument("--no-graph", action="store_true",
                        help="Skip graph, use empty responses (evaluator-only test)")
    args = parser.parse_args()

    # ── Load golden dataset ───────────────────────────────────────────────
    with open(GOLDEN_DATASET_PATH, encoding="utf-8") as f:
        all_cases = json.load(f)

    if args.category:
        all_cases = [tc for tc in all_cases
                     if args.category.lower() in tc["category"].lower()]

    if args.limit:
        all_cases = all_cases[:args.limit]

    print(f"\n{BOLD}Vaakil RAG Evaluation Suite{RESET}")
    print(f"Running {len(all_cases)} test cases | Model: {settings.ollama_model}")
    print(f"Qdrant: {settings.qdrant_cluster_url[:40]}…")

    # ── Load pre-computed responses if provided ───────────────────────────
    pre_responses: dict[str, str] = {}
    if args.responses:
        with open(args.responses, encoding="utf-8") as f:
            pre_responses = json.load(f)
        print(f"Using pre-computed responses from: {args.responses}")

    # ── Initialise embedding model + Qdrant (needed for graph run) ────────
    if not args.no_graph and not pre_responses:
        print("\nLoading embedding model…")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(
            settings.embed_model_name, trust_remote_code=True
        )
        def _embed(text: str) -> list[float]:
            return _model.encode(text, normalize_embeddings=True, show_progress_bar=False).tolist()
        from app.db import qdrant as qmod
        qmod.set_embed_fn(_embed)
        print("Embedding model ready.\n")

    # ── Run evaluations ───────────────────────────────────────────────────
    evaluator = RAGEvaluator(
        model_name=settings.ollama_model,
        ollama_url=settings.ollama_base_url,
    )
    results: list[EvalResult] = []
    t_start = time.perf_counter()

    for i, tc in enumerate(all_cases, 1):
        pre_resp = pre_responses.get(tc["id"]) if pre_responses else (
            "" if args.no_graph else None
        )
        result = await evaluate_one(tc, evaluator, pre_computed_response=pre_resp)
        results.append(result)
        print_case_result(tc, result, i, len(all_cases))

    total_time = time.perf_counter() - t_start

    # ── Aggregate report ──────────────────────────────────────────────────
    print_aggregate(results, total_time)

    # ── Save reports ──────────────────────────────────────────────────────
    run_dir = RESULTS_DIR / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    print(f"Saving reports to {run_dir}/")
    summary = save_reports(results, all_cases, run_dir)

    print(f"\n{BOLD}FINAL SYSTEM LEGAL ACCURACY: "
          f"{_score_colour(summary['avg_correctness'])}"
          f"{summary['avg_correctness']:.0%}{RESET}")
    print(f"{BOLD}COMPOSITE SCORE: "
          f"{_score_colour(summary['avg_composite'])}"
          f"{summary['avg_composite']:.0%}{RESET}\n")


if __name__ == "__main__":
    asyncio.run(main())