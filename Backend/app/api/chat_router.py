"""
api/chat_router.py
==================
Upgraded chat router with:
  1. LangGraph AsyncPostgresSaver for automatic agent_checkpoints
  2. chat_messages table — every user + AI message persisted per-row
  3. chat_sessions table — sidebar entries created/touched on first message
  4. SSEPlanShown event — all plan steps streamed to UI before execution
  5. Message windowing — last 20 messages fed to LLM, all shown to UI
  6. Auto-title generation after first AI response

Install: pip install langgraph-checkpoint-postgres
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.workflow.graph_builder import build_graph
from app.workflow.state import GraphState, EntityMemory
from app.db.postgres import (
    get_db,
    create_session, get_session, get_user_sessions, touch_session,
    update_session_title,
    save_message, get_all_messages, get_windowed_messages,ChatSessionModel,
    ChatMessageModel
)
from app.db.schemas import (
    ChatRequest, ChatHistoryResponse, ChatMessageOut,
    CreateSessionRequest, CreateSessionResponse,
    SessionListResponse, ChatSessionOut, SessionResponse,
)
from app.core.security import get_current_user
from app.core.config import settings

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

# ---------------------------------------------------------------------------
# LangGraph checkpointer setup
# Uses AsyncPostgresSaver to auto-save GraphState after every node.
# This means if the user closes their browser mid-agent, the graph
# resumes from exactly where it left off on the next request.
# ---------------------------------------------------------------------------

_checkpointer = None

async def _get_checkpointer():
    """
    Lazy-initialise the AsyncPostgresSaver checkpointer.
    Creates the agent_checkpoints table automatically on first use.
    """
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        import asyncpg

        # Build a clean asyncpg DSN (no channel_binding)
        from urllib.parse import urlparse, urlencode, parse_qs, urlunparse
        raw = settings.DATABASE_URL
        parsed = urlparse(raw)
        qs = {k: v for k, v in parse_qs(parsed.query).items()
              if k not in {"channel_binding", "sslmode"}}
        clean_url = urlunparse((
            "postgresql", parsed.netloc, parsed.path,
            parsed.params, urlencode(qs, doseq=True), parsed.fragment,
        ))

        pool = await asyncpg.create_pool(clean_url, ssl="require", min_size=1, max_size=5)
        _checkpointer = AsyncPostgresSaver(pool)
        await _checkpointer.setup()   # creates checkpoints table
        logger.info("[ChatRouter] AsyncPostgresSaver ready")
    except Exception as e:
        logger.warning(
            "[ChatRouter] AsyncPostgresSaver unavailable (%s) — "
            "running without checkpointing (in-memory only)", e
        )
        _checkpointer = None
    return _checkpointer


# ---------------------------------------------------------------------------
# Title generator — called after first AI response
# Uses a tiny LLM call to generate a 6-word sidebar title.
# ---------------------------------------------------------------------------

async def _generate_title(user_message: str) -> str:
    """Generate a concise sidebar title from the user's first message."""
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=settings.OLLAMA_MODEL, base_url=settings.OLLAMA_BASE_URL, temperature=0)
        response = await llm.ainvoke(
            f"Summarise this legal query in 5-7 words for a sidebar title. "
            f"No punctuation. Just the title.\n\nQuery: {user_message[:200]}"
        )
        title = response.content.strip().strip('"').strip("'")
        return title[:200] if title else user_message[:60]
    except Exception:
        return user_message[:60]


# ===========================================================================
# SSE streaming helper
# ===========================================================================

async def _stream_graph(
    initial_state: GraphState,
    session_id:    str,
    db:            AsyncSession,
) -> AsyncGenerator[str, None]:
    
    checkpointer = await _get_checkpointer()
    graph        = build_graph(checkpointer=checkpointer)
    config       = {"configurable": {"thread_id": session_id}}

    final_response_text = ""
    plan_shown_emitted  = False
    
    # Track how many messages we've already streamed so we don't restream 
    # the entire history every time a node updates the state.
    messages_streamed = len(initial_state.get("messages") or [])

    try:
        async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, partial in chunk.items():

                # ── 1. Plan emission ──────────────────────────────────────
                if "plan_steps" in partial:
                    steps = partial["plan_steps"]
                    
                    # Force the type to "plan_update" so Dashboard.jsx catches it
                    event = {
                        "type": "plan_update", 
                        "plan_steps": [
                            {
                                "step_id":        s["step_id"],
                                "description":    s["description"],
                                "tool_hint":      s["tool_hint"],
                                "status":         s["status"],
                                "result_summary": s.get("result_summary"),
                            }
                            for s in steps
                        ]
                    }
                    yield f"data: {json.dumps(event)}\n\n"

                # ── 2. Thinking / Agent Thoughts (Deduplicated) ────────────
                current_messages = partial.get("messages", [])
                
                # Only process NEW messages added in this specific chunk
                if len(current_messages) > messages_streamed:
                    new_msgs = current_messages[messages_streamed:]
                    
                    for msg in new_msgs:
                        role = msg.get("role", "")
                        if role in ("thinking", "agent_thought"):
                            # Force the event type to "agent_thought" so apiClient catches it
                            event = {
                                "type": "agent_thought",
                                "agent": msg.get("agent_label", node_name),
                                "content": msg["content"]
                            }
                            yield f"data: {json.dumps(event)}\n\n"
                            
                    # Update our tracker
                    messages_streamed = len(current_messages)

                # ── 3. Final response ──────────────────────────────────────
                # ── 3. Final response ──────────────────────────────────────
                if partial.get("final_response"):
                    final_response_text = partial["final_response"]
                    event = {
                        "type":     "final_response",
                        "content":  final_response_text,
                        "pdf_path": partial.get("draft_pdf_path")  # <--- NEW: Send the PDF to React!
                    }
                    yield f"data: {json.dumps(event)}\n\n"

                # ── 4. Error ───────────────────────────────────────────────
                if partial.get("error"):
                    yield f"data: {json.dumps({'type': 'error', 'message': partial['error']})}\n\n"

    # ... (Keep your existing except and finally blocks exactly the same) ...

    except Exception as exc:
        logger.exception("[ChatRouter] Graph error: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    finally:
        # Persist AI response to chat_messages
        if final_response_text:
            try:
                await save_message(db, session_id, "ai", final_response_text)
                await touch_session(db, session_id)
                await db.commit()
            except Exception as e:
                logger.warning("[ChatRouter] Failed to persist AI message: %s", e)

        yield f"data: {json.dumps({'type': 'done'})}\n\n"


# ===========================================================================
# Endpoints
# ===========================================================================

@router.post("/sessions", response_model=CreateSessionResponse, status_code=201)
async def create_new_session(
    body:         CreateSessionRequest = CreateSessionRequest(),
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new chat session (called when user clicks 'New Chat')."""
    session = await create_session(db, str(current_user.id), body.title or "New conversation")
    return CreateSessionResponse(
        session_id=str(session.session_id),
        title=session.title,
    )


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return all sessions for sidebar display, most recent first."""
    sessions = await get_user_sessions(db, str(current_user.id))
    return SessionListResponse(sessions=[
        ChatSessionOut(
            session_id=str(s.session_id),
            title=s.title,
            created_at=s.created_at,
            updated_at=s.updated_at,
        )
        for s in sessions
    ])


@router.get("/sessions/{session_id}/messages", response_model=ChatHistoryResponse)
async def get_session_messages(
    session_id:   str,
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Return ALL messages for a session (for React UI display).
    The LLM only receives a windowed subset — handled in post_message.
    """
    msgs = await get_all_messages(db, session_id)
    return ChatHistoryResponse(
        session_id=session_id,
        messages=[
            ChatMessageOut(
                message_id  = str(m.message_id),
                role        = m.role,
                content     = m.content,
                agent_label = m.agent_label,
                created_at  = m.created_at,
            )
            for m in msgs
        ],
    )


@router.post("/message", response_model=None)
async def post_message(
    req:          ChatRequest,
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Main streaming endpoint.

    1. Ensures the session exists in chat_sessions
    2. Persists the user message to chat_messages
    3. Loads last 20 messages as LLM context window
    4. Builds GraphState and streams via SSE
    5. Generates a sidebar title on the first message
    """
    session_id = req.session_id

    # Ensure session row exists
    session_row = await get_session(db, session_id)
    if not session_row:
        session_row = await create_session(db, str(current_user.id))
        session_id = str(session_row.session_id)
    await db.commit()

    # Persist human message
    await save_message(db, session_id, "human", req.message)
    await db.commit()

    # Build LLM context window (last 20 messages)
    windowed = await get_windowed_messages(db, session_id, window=20)
    prior_messages = [
        {
            "role":        m.role,
            "content":     m.content,
            "agent_label": m.agent_label,
            "timestamp":   m.created_at.isoformat() if m.created_at else None,
        }
        for m in windowed
    ]

    # Load entity_memory from LangGraph checkpoint (if available)
    entity_memory: EntityMemory = _empty_memory()
    entity_memory.update({k: v for k, v in req.entity_overrides.items() if v})

    # Build initial GraphState
    initial_state: GraphState = {
        "session_id":           session_id,
        "user_id":              str(current_user.id),
        "raw_query":            req.message,
        "resolved_query":       "",
        "entity_memory":        entity_memory,
        "plan_steps":           [],
        "current_step_index":   0,
        "rrf_config": {
            "dense_top_k": 10, "sparse_top_k": 10,
            "rrf_k": 60, "alpha": 0.7, "score_threshold": 0.01,
        },
        "evidence":             [],
        "retrieval_attempts":   0,
        "last_search_query":    None,
        "calculated_dues":      {},
        "compliance_notes":     [],
        "clarification_needed": [],
        "form_template":        None,
        "form_fields_collected": {},
        "draft_html":           None,
        "draft_pdf_path":       None,
        "final_response":       None,
        "reviewer_critique":    None,
        "review_attempts":      0,
        "messages":             prior_messages,
        "is_complete":          False,
        "error":                None,
    }

    # Auto-generate sidebar title on first message
    if len(prior_messages) <= 1:
        title = await _generate_title(req.message)
        await update_session_title(db, session_id, title)
        await db.commit()

    return StreamingResponse(
        _stream_graph(initial_state, session_id, db),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id:   str,
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Delete a session and ALL its messages (cascade).
    Also deletes LangGraph checkpoints for this thread.
    """
    import uuid as _uuid
    try:
        sid = _uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid session_id format")
 
    # Verify session belongs to this user
    result = await db.execute(
        select(ChatSessionModel).where(
            ChatSessionModel.session_id == sid,
            ChatSessionModel.user_id    == current_user.id,
        )
    )
    session_row = result.scalar_one_or_none()
    if not session_row:
        raise HTTPException(status_code=404, detail="Session not found")
 
    # cascade="all, delete-orphan" on the relationship means SQLAlchemy
    # will DELETE all chat_messages rows for this session automatically.
    await db.delete(session_row)
    await db.commit()
 
    # Optionally clean up LangGraph checkpoints (if using AsyncPostgresSaver)
    # The checkpoint table uses thread_id = session_id
    try:
        await db.execute(
            text("DELETE FROM checkpoints WHERE thread_id = :tid"),
            {"tid": session_id},
        )
        await db.commit()
    except Exception:
        pass   # checkpoint table may not exist yet — not critical

# ===========================================================================
# Legacy endpoint (kept for backward compat)
# ===========================================================================

@router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session_legacy(
    session_id:   str,
    current_user  = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    msgs = await get_all_messages(db, session_id)
    return SessionResponse(
        session_id=session_id,
        messages=[{"role": m.role, "content": m.content} for m in msgs],
        entity_memory={},
    )


# ===========================================================================
# Utility
# ===========================================================================

def _empty_memory() -> EntityMemory:
    return EntityMemory(
        user_name=None, employer_name=None, user_role=None,
        date_of_joining=None, date_of_termination=None,
        monthly_basic_salary=None, monthly_da=None,
        pf_months_unpaid=None, notice_period_days=None,
        state_of_employment=None, establishment_name=None,
        sub_domain=None, any_other={},
    )