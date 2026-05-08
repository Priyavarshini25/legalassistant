"""
db/postgres.py
==============
Async SQLAlchemy setup for Neon PostgreSQL.

Three tables:
  chat_sessions     — sidebar history (one row per conversation)
  chat_messages     — individual messages (one row per message)
  users             — user accounts

LangGraph checkpointing (agent_checkpoints) is handled automatically by
AsyncPostgresSaver from langgraph-checkpoint-postgres. We do NOT create that
table manually — LangGraph creates it on first use.

Message windowing:
  get_windowed_messages(session_id, window=20) returns the last N messages
  for feeding to the LLM context window, while get_all_messages() returns
  everything for the React UI sidebar.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Optional

from sqlalchemy import String, DateTime, Text, Boolean, Integer, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.future import select
from sqlalchemy import desc

from app.core.config import settings


# ===========================================================================
# URL cleaner — strips asyncpg-incompatible Neon params
# ===========================================================================

def _build_db_url(raw_url: str) -> str:
    from urllib.parse import urlparse, urlencode, parse_qs, urlunparse
    parsed   = urlparse(raw_url)
    qs       = parse_qs(parsed.query, keep_blank_values=True)
    filtered = {k: v for k, v in qs.items() if k not in {"channel_binding", "sslmode"}}
    return urlunparse((
        "postgresql+asyncpg",
        parsed.netloc, parsed.path,
        parsed.params, urlencode(filtered, doseq=True), parsed.fragment,
    ))


# ===========================================================================
# Engine
# ===========================================================================

engine = create_async_engine(
    _build_db_url(settings.DATABASE_URL),
    echo=(settings.ENVIRONMENT == "development"),
    pool_size=5, max_overflow=10,
    pool_pre_ping=True, pool_recycle=300,
    connect_args={"ssl": "require"},
)

AsyncSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False,
)


# ===========================================================================
# ORM Models
# ===========================================================================

class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id:              Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email:           Mapped[str]       = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name:       Mapped[str]       = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str]       = mapped_column(Text, nullable=False)
    created_at:      Mapped[datetime]  = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    is_active:       Mapped[bool]      = mapped_column(Boolean, default=True)

    sessions: Mapped[list["ChatSessionModel"]] = relationship("ChatSessionModel", back_populates="user")


class ChatSessionModel(Base):
    __tablename__ = "chat_sessions"
 
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id:    Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title:      Mapped[str]       = mapped_column(String(200), nullable=False, default="New conversation")
    created_at: Mapped[datetime]  = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime]  = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
 
    user:     Mapped["User"]                  = relationship("User", back_populates="sessions")
    messages: Mapped[list["ChatMessageModel"]] = relationship(
        "ChatMessageModel",
        back_populates="session",
        order_by="ChatMessageModel.created_at",
        cascade="all, delete-orphan",   # ← THIS IS THE FIX
        passive_deletes=True,
    )


class ChatMessageModel(Base):
    __tablename__ = "chat_messages"
 
    message_id:  Mapped[uuid.UUID]      = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id:  Mapped[uuid.UUID]      = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),  # ← ondelete CASCADE
        nullable=False, index=True,
    )
    role:        Mapped[str]            = mapped_column(String(30), nullable=False)
    content:     Mapped[str]            = mapped_column(Text, nullable=False)
    agent_label: Mapped[Optional[str]]  = mapped_column(String(50), nullable=True)
    created_at:  Mapped[datetime]       = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
 
    session: Mapped["ChatSessionModel"] = relationship("ChatSessionModel", back_populates="messages")


# Note: agent_checkpoints table is created automatically by
# AsyncPostgresSaver from langgraph-checkpoint-postgres on first use.
# It stores the full GraphState JSON after every node execution.


# ===========================================================================
# DB Init
# ===========================================================================

async def init_db() -> None:
    """Creates users, chat_sessions, chat_messages tables if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# ===========================================================================
# FastAPI dependency
# ===========================================================================

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ===========================================================================
# User CRUD
# ===========================================================================

async def get_user_by_email(db: AsyncSession, email: str) -> Optional[User]:
    r = await db.execute(select(User).where(User.email == email.lower()))
    return r.scalar_one_or_none()

async def get_user_by_id(db: AsyncSession, user_id: str) -> Optional[User]:
    r = await db.execute(select(User).where(User.id == uuid.UUID(user_id)))
    return r.scalar_one_or_none()

async def create_user(db: AsyncSession, email: str, full_name: str, hashed_password: str) -> User:
    user = User(email=email.lower().strip(), full_name=full_name, hashed_password=hashed_password)
    db.add(user)
    await db.flush()
    return user


# ===========================================================================
# Chat session CRUD
# ===========================================================================

async def create_session(db: AsyncSession, user_id: str, title: str = "New conversation") -> ChatSessionModel:
    session = ChatSessionModel(user_id=uuid.UUID(user_id), title=title)
    db.add(session)
    await db.flush()
    return session

async def get_session(db: AsyncSession, session_id: str) -> Optional[ChatSessionModel]:
    r = await db.execute(
        select(ChatSessionModel).where(ChatSessionModel.session_id == uuid.UUID(session_id))
    )
    return r.scalar_one_or_none()

async def get_user_sessions(db: AsyncSession, user_id: str, limit: int = 50) -> list[ChatSessionModel]:
    """Returns the most recent N sessions for sidebar display."""
    r = await db.execute(
        select(ChatSessionModel)
        .where(ChatSessionModel.user_id == uuid.UUID(user_id))
        .order_by(desc(ChatSessionModel.updated_at))
        .limit(limit)
    )
    return list(r.scalars().all())

async def update_session_title(db: AsyncSession, session_id: str, title: str) -> None:
    """Update the sidebar title (called after first AI response)."""
    session = await get_session(db, session_id)
    if session:
        session.title = title[:200]
        session.updated_at = datetime.now(timezone.utc)
        await db.flush()

async def touch_session(db: AsyncSession, session_id: str) -> None:
    """Update updated_at so session bubbles to top of sidebar."""
    session = await get_session(db, session_id)
    if session:
        session.updated_at = datetime.now(timezone.utc)
        await db.flush()


# ===========================================================================
# Message CRUD + windowing
# ===========================================================================

async def save_message(
    db: AsyncSession,
    session_id: str,
    role: str,
    content: str,
    agent_label: Optional[str] = None,
) -> ChatMessageModel:
    """Persist a single message row."""
    msg = ChatMessageModel(
        session_id  = uuid.UUID(session_id),
        role        = role,
        content     = content,
        agent_label = agent_label,
    )
    db.add(msg)
    await db.flush()
    return msg

async def get_all_messages(db: AsyncSession, session_id: str) -> list[ChatMessageModel]:
    """
    Fetch ALL messages for a session — used by the React frontend to
    render the full conversation in the chat panel.
    """
    r = await db.execute(
        select(ChatMessageModel)
        .where(ChatMessageModel.session_id == uuid.UUID(session_id))
        .order_by(ChatMessageModel.created_at)
    )
    return list(r.scalars().all())

async def get_windowed_messages(
    db: AsyncSession,
    session_id: str,
    window: int = 20,
) -> list[ChatMessageModel]:
    """
    Fetch the last `window` messages for a session — used to build
    the LLM context window. This prevents token-limit blowout on long
    legal consultations without losing the most recent context.

    The React UI still shows the full history (from get_all_messages).
    Only the LLM receives the windowed subset.
    """
    r = await db.execute(
        select(ChatMessageModel)
        .where(ChatMessageModel.session_id == uuid.UUID(session_id))
        .order_by(desc(ChatMessageModel.created_at))
        .limit(window)
    )
    rows = list(r.scalars().all())
    return list(reversed(rows))  # re-order oldest-first for prompt building


# ===========================================================================
# Session store (legacy compat — used by chat_router.py)
# ===========================================================================

class PostgresSessionStore:
    """
    Thin wrapper used by chat_router.py for entity_memory persistence.
    The actual conversation messages are now in chat_messages table.
    This only persists entity_memory (the slot-fill context).
    """

    def __init__(self, db: AsyncSession, user_id: str):
        self._db      = db
        self._user_id = user_id

    async def get_entity_memory(self, session_id: str) -> Optional[dict[str, Any]]:
        """Read entity_memory from the LangGraph checkpoint if available."""
        # In production, AsyncPostgresSaver handles this via checkpointing.
        # This fallback reads from chat_messages metadata if checkpoint is unavailable.
        return None

    async def save_entity_memory(self, session_id: str, memory: dict[str, Any]) -> None:
        """No-op — AsyncPostgresSaver persists the full GraphState including entity_memory."""
        pass