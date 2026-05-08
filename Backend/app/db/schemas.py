"""
db/schemas.py
=============
Pydantic v2 DTOs — upgraded to support:
  - Chat session sidebar (session list response)
  - Per-row message storage
  - plan_shown SSE event (all steps shown before execution)
  - LangGraph AsyncPostgresSaver thread_id config
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, EmailStr
import uuid


# ===========================================================================
# Auth
# ===========================================================================

class UserRegisterRequest(BaseModel):
    email:     EmailStr
    password:  str = Field(..., min_length=8)
    full_name: str = Field(..., min_length=2)

class UserLoginRequest(BaseModel):
    email:    EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int

class UserProfileResponse(BaseModel):
    id:         uuid.UUID
    email:      str
    full_name:  str
    created_at: datetime
    model_config = {"from_attributes": True}


# ===========================================================================
# Chat session (sidebar)
# ===========================================================================

class ChatSessionOut(BaseModel):
    """One entry in the sidebar session list."""
    session_id: str
    title:      str
    created_at: datetime
    updated_at: datetime
    model_config = {"from_attributes": True}

class SessionListResponse(BaseModel):
    sessions: list[ChatSessionOut]

class CreateSessionRequest(BaseModel):
    """Optionally pass a title; backend will auto-generate after first message."""
    title: Optional[str] = None

class CreateSessionResponse(BaseModel):
    session_id: str
    title:      str


# ===========================================================================
# Chat messages
# ===========================================================================

class ChatMessageOut(BaseModel):
    """A single message row as returned to the frontend."""
    message_id:  str
    role:        Literal["human", "ai", "agent_thought", "system"]
    content:     str
    agent_label: Optional[str]  = None
    created_at:  Optional[datetime] = None
    model_config = {"from_attributes": True}

class ChatHistoryResponse(BaseModel):
    session_id: str
    messages:   list[ChatMessageOut]

class ChatRequest(BaseModel):
    """POST /api/chat/message — the main streaming endpoint."""
    session_id:       str = Field(default_factory=lambda: str(uuid.uuid4()))
    message:          str = Field(..., min_length=1, max_length=3000)
    entity_overrides: dict[str, Any] = Field(default_factory=dict)


# ===========================================================================
# Plan step (UI display)
# ===========================================================================

class PlanStepOut(BaseModel):
    step_id:         int
    description:     str
    tool_hint:       Literal["retrieve", "compare", "draft", "clarify", "synthesise"]
    collection_hint: Optional[str] = None   # which Qdrant DB will be searched
    status:          Literal["pending", "in_progress", "complete", "failed"]
    result_summary:  Optional[str] = None


# ===========================================================================
# SSE events — streamed by chat_router.py
# ===========================================================================

class SSEThinking(BaseModel):
    """Planner / agent internal thought — shown in AgentThinking panel."""
    type:        Literal["thinking"]
    agent:       str
    content:     str

class SSEPlanShown(BaseModel):
    """
    NEW: Emitted ONCE after the Planner finishes, BEFORE any step executes.
    Sends ALL plan steps to the UI so the user sees the full plan upfront.
    This is the event that populates the AgentThinking plan progress bar.
    """
    type:       Literal["plan_shown"]
    plan_steps: list[PlanStepOut]

class SSEPlanUpdate(BaseModel):
    """Emitted after EACH step completes — updates step status in the UI."""
    type:       Literal["plan_update"]
    plan_steps: list[PlanStepOut]

class SSEAgentThought(BaseModel):
    """Intermediate agent reasoning — shown in AgentThinking thoughts feed."""
    type:    Literal["agent_thought"]
    agent:   str
    content: str

class SSEFinalResponse(BaseModel):
    """The approved final answer from the Synthesiser."""
    type:     Literal["final_response"]
    content:  str
    pdf_path: Optional[str] = None

class SSEError(BaseModel):
    type:    Literal["error"]
    message: str

class SSEDone(BaseModel):
    type: Literal["done"]

class SessionResponse(BaseModel):
    session_id:    str
    messages:      list[dict]
    entity_memory: dict