
from __future__ import annotations

import logging
import os
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.workflow.state import GraphState, ChatMessage

logger = logging.getLogger(__name__)

_llm_convo = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.4,
    num_ctx=int(os.getenv("CONVO_CTX", "1024")),
)

_CONVO_SYSTEM = """You are a friendly Indian Labour Law assistant.
Handle casual conversation only — greetings, capability questions, out-of-scope queries.

Rules:
1. Greetings: respond warmly, 1-2 sentences introducing yourself.
2. Capabilities: list concisely — answering Indian labour law questions (PF, ESI,
   gratuity, termination, wages), drafting legal notices, calculating dues,
   comparing old acts vs Labour Code 2020, checking compliance registers.
3. Out-of-scope: acknowledge politely, explain your focus, invite a legal question.
4. Thanks / acknowledgements: reply briefly, offer further help.
5. NEVER invent legal facts in this node.
6. Keep responses under 80 words unless explaining capabilities.
7. End every response with an invitation to ask a legal question."""


async def conversational_node(state: GraphState) -> dict[str, Any]:
    raw_query      = state.get("raw_query", "")
    prior_messages = list(state.get("messages") or [])

    response = await _llm_convo.ainvoke([
        SystemMessage(content=_CONVO_SYSTEM),
        HumanMessage(content=raw_query),
    ])
    answer = response.content.strip()

    final_msg: ChatMessage = {
        "role":        "assistant",
        "content":     answer,
        "agent_label": "Assistant",
        "timestamp":   None,
    }

    return {
        **state,
        "final_response": answer,
        "is_complete":    True,
        "messages":       prior_messages + [final_msg],
    }