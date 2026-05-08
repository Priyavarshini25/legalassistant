/**
 * pages/ChatPage.jsx
 * ==================
 * Three-panel chat layout:
 *   [Sidebar] | [Chat window] | [Agent panel]
 *
 * Handles:
 *   - Loading session list from DB
 *   - Creating new sessions
 *   - Loading message history per session
 *   - SSE streaming with plan_shown, plan_update, agent_thought, final_response
 *   - Message windowing (UI shows all, LLM gets last 20)
 */

import { useState, useEffect, useRef, useCallback } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import Sidebar    from "../components/Sidebar";
import AgentPanel from "../components/Agentpanel";
import { streamChat } from "../services/apiClient";
import api from "../services/apiClient";

const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export default function ChatPage() {
  const navigate      = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  // ── Session state ────────────────────────────────────────────────────────
  const [sessions,         setSessions]         = useState([]);
  const [activeSessionId,  setActiveSessionId]  = useState(null);
  const [sessionsLoading,  setSessionsLoading]  = useState(true);

  // ── Chat state ───────────────────────────────────────────────────────────
  const [messages,    setMessages]    = useState([]);    // displayed in chat
  const [inputText,   setInputText]   = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);

  // ── Agent panel state ────────────────────────────────────────────────────
  const [resolvedQuery,  setResolvedQuery]  = useState(null);
  const [planSteps,      setPlanSteps]      = useState([]);
  const [agentThoughts,  setAgentThoughts]  = useState([]);

  const chatBottomRef = useRef(null);

  // ── Load sidebar sessions ─────────────────────────────────────────────────
  useEffect(() => {
    api.get("/api/chat/sessions")
      .then(r => setSessions(r.data.sessions || []))
      .catch(console.error)
      .finally(() => setSessionsLoading(false));
  }, []);

  // ── Restore session from URL ──────────────────────────────────────────────
  useEffect(() => {
    const sid = searchParams.get("session");
    if (sid) loadSession(sid);
  }, []);

  // ── Auto-scroll chat ──────────────────────────────────────────────────────
  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // ── Session loading ───────────────────────────────────────────────────────
  async function loadSession(sessionId) {
    setActiveSessionId(sessionId);
    setSearchParams({ session: sessionId });
    resetAgentPanel();
    try {
      const r = await api.get(`/api/chat/sessions/${sessionId}/messages`);
      const msgs = (r.data.messages || []).map(m => ({
        id:         m.message_id,
        role:       m.role === "human" ? "user" : m.role === "ai" ? "assistant" : m.role,
        content:    m.content,
        agentLabel: m.agent_label,
        timestamp:  m.created_at,
      }));
      setMessages(msgs);
    } catch (e) {
      console.error("Failed to load messages:", e);
    }
  }

  // ── New chat ──────────────────────────────────────────────────────────────
  async function handleNewChat() {
    try {
      const r = await api.post("/api/chat/sessions", {});
      const newSid = r.data.session_id;
      setSessions(prev => [{ session_id: newSid, title: "New consultation", updated_at: new Date().toISOString() }, ...prev]);
      setActiveSessionId(newSid);
      setSearchParams({ session: newSid });
      setMessages([]);
      resetAgentPanel();
    } catch (e) {
      console.error("Failed to create session:", e);
    }
  }

  function resetAgentPanel() {
    setResolvedQuery(null);
    setPlanSteps([]);
    setAgentThoughts([]);
  }

  // ── Send message ──────────────────────────────────────────────────────────
  async function handleSend() {
    const text = inputText.trim();
    if (!text || isStreaming) return;

    // Ensure we have a session
    let sessionId = activeSessionId;
    if (!sessionId) {
      const r  = await api.post("/api/chat/sessions", {});
      sessionId = r.data.session_id;
      setSessions(prev => [
        { session_id: sessionId, title: "New consultation", updated_at: new Date().toISOString() },
        ...prev,
      ]);
      setActiveSessionId(sessionId);
      setSearchParams({ session: sessionId });
    }

    // Append user bubble
    const userMsg = { id: Date.now(), role: "user", content: text };
    setMessages(prev => [...prev, userMsg]);
    setInputText("");
    setIsStreaming(true);
    resetAgentPanel();

    // Placeholder AI bubble
    const aiId  = Date.now() + 1;
    const aiMsg = { id: aiId, role: "assistant", content: "", streaming: true };
    setMessages(prev => [...prev, aiMsg]);

    // Abort controller for cancellation
    const controller  = new AbortController();
    abortRef.current  = controller;

    try {
      await streamChat({
        sessionId,
        message: text,
        signal:  controller.signal,

        onAgentThought: ({ agent, content, role }) => {
          // Extract resolved query from Planner thinking message
          if (agent === "Planner" && content.startsWith("Resolving")) {
            const match = content.match(/`(.+?)`/);
            if (match) setResolvedQuery(match[1]);
          }
          setAgentThoughts(prev => [...prev, { agent, content, role: role || "agent_thought" }]);
        },

        onPlanShown: ({ plan_steps }) => {
          setPlanSteps(plan_steps);
        },

        onPlanUpdate: ({ plan_steps }) => {
          setPlanSteps(plan_steps);
        },

        onFinalResponse: ({ content, pdf_path }) => {
          setMessages(prev => prev.map(m =>
            m.id === aiId ? { ...m, content, streaming: false, pdfPath: pdf_path } : m
          ));
          // Update sidebar title
          setSessions(prev => prev.map(s =>
            s.session_id === sessionId ? { ...s, updated_at: new Date().toISOString() } : s
          ));
        },

        onError: ({ message }) => {
          setMessages(prev => prev.map(m =>
            m.id === aiId ? { ...m, content: `Error: ${message}`, streaming: false, isError: true } : m
          ));
        },

        onDone: () => {
          setIsStreaming(false);
          abortRef.current = null;
        },
      });
    } catch (err) {
      if (err.name !== "AbortError") {
        setMessages(prev => prev.map(m =>
          m.id === aiId ? { ...m, content: "Connection error. Please try again.", streaming: false, isError: true } : m
        ));
      }
      setIsStreaming(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); }
  }

  function handleStop() {
    abortRef.current?.abort();
    setIsStreaming(false);
  }

  return (
    <div style={s.root}>
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={loadSession}
        onNewChat={handleNewChat}
        isLoading={sessionsLoading}
      />

      {/* Chat panel */}
      <div style={s.chatPanel}>
        {/* Messages */}
        <div style={s.messageList}>
          {messages.length === 0 && !isStreaming && <WelcomePrompt onExample={t => setInputText(t)} />}
          {messages.map(msg => <MessageBubble key={msg.id} msg={msg} />)}
          <div ref={chatBottomRef} />
        </div>

        {/* Input */}
        <div style={s.inputArea}>
          <textarea
            value={inputText}
            onChange={e => setInputText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Describe your legal situation…"
            rows={1}
            disabled={isStreaming}
            style={s.textarea}
          />
          {isStreaming ? (
            <button onClick={handleStop} style={{ ...s.sendBtn, background: "var(--error-bg)", color: "var(--error)", border: "1px solid var(--error)" }}>
              ■ Stop
            </button>
          ) : (
            <button onClick={handleSend} disabled={!inputText.trim()} style={s.sendBtn}>
              Send →
            </button>
          )}
        </div>
        <div style={s.inputHint}>Press Enter to send · Shift+Enter for new line</div>
      </div>

      {/* Agent panel */}
      <AgentPanel
        resolvedQuery={resolvedQuery}
        planSteps={planSteps}
        agentThoughts={agentThoughts}
        isStreaming={isStreaming}
      />
    </div>
  );
}

/* ── Message bubble ──────────────────────────────────────────────────────── */

function MessageBubble({ msg }) {
  const isUser   = msg.role === "user";
  const isError  = msg.isError;

  return (
    <div style={{ ...s.msgRow, justifyContent: isUser ? "flex-end" : "flex-start", animation: "fadeIn 0.25s ease" }}>
      {!isUser && <div style={s.avatar}>⚖</div>}
      <div style={{ ...s.bubble, ...(isUser ? s.userBubble : s.aiBubble), ...(isError ? s.errorBubble : {}) }}>
        {!isUser && msg.agentLabel && (
          <div style={s.bubbleAgent}>{msg.agentLabel}</div>
        )}
        <div style={s.bubbleText}>
          {msg.streaming && !msg.content ? (
            <span style={s.streamingDots}>
              <span style={{ ...s.dot3, animationDelay: "0s" }} />
              <span style={{ ...s.dot3, animationDelay: "0.15s" }} />
              <span style={{ ...s.dot3, animationDelay: "0.30s" }} />
            </span>
          ) : (
            <MarkdownText text={msg.content} />
          )}
        </div>
        {msg.pdfPath && (
          <a
            href={`${BASE_URL}/files/${msg.pdfPath}`}
            download
            style={s.pdfLink}
          >
            ↓ Download PDF
          </a>
        )}
      </div>
    </div>
  );
}

function MarkdownText({ text }) {
  if (!text) return null;
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) => {
        if (p.startsWith("**") && p.endsWith("**")) return <strong key={i}>{p.slice(2,-2)}</strong>;
        if (p.startsWith("`")  && p.endsWith("`"))  return <code key={i} style={s.inlineCode}>{p.slice(1,-1)}</code>;
        return p.split("\n").map((line, j, arr) => (
          <span key={`${i}-${j}`}>{line}{j < arr.length - 1 && <br/>}</span>
        ));
      })}
    </>
  );
}

function WelcomePrompt({ onExample }) {
  const examples = [
    "My employer hasn't paid PF for 6 months and just fired me. Draft a legal notice.",
    "What are my rights if I was terminated without 30 days notice under IDA 1947?",
    "Compare gratuity calculation under old Payment of Gratuity Act vs new Social Security Code.",
    "What compliance registers must a factory with 50 workers maintain?",
  ];
  return (
    <div style={s.welcome}>
      <div style={s.welcomeIcon}>⚖</div>
      <div style={s.welcomeTitle}>Indian Labour Law Consultation</div>
      <div style={s.welcomeDesc}>Describe your situation and the agent pipeline will research applicable acts, verify citations, and draft legal documents.</div>
      <div style={s.exampleGrid}>
        {examples.map(ex => (
          <button key={ex} onClick={() => onExample(ex)} style={s.exampleBtn}>{ex}</button>
        ))}
      </div>
    </div>
  );
}

/* ── Styles ──────────────────────────────────────────────────────────────── */
const s = {
  root: {
    display: "flex", height: "100vh", overflow: "hidden",
    background: "var(--bg-page)",
    fontFamily: "var(--font-sans)",
  },
  chatPanel: {
    flex: 1, display: "flex", flexDirection: "column",
    minWidth: 0, height: "100%",
    background: "var(--bg-page)",
  },
  messageList: {
    flex: 1, overflowY: "auto",
    padding: "24px 20px",
    display: "flex", flexDirection: "column", gap: 16,
  },

  msgRow: { display: "flex", alignItems: "flex-end", gap: 10 },
  avatar: {
    width: 30, height: 30, borderRadius: "50%",
    background: "var(--bg-elevated)", border: "1px solid var(--border)",
    display: "flex", alignItems: "center", justifyContent: "center",
    fontSize: 13, color: "var(--accent)", flexShrink: 0,
  },
  bubble: {
    maxWidth: "72%", borderRadius: "var(--radius-md)",
    padding: "12px 16px",
  },
  userBubble: {
    background: "var(--accent-light)", border: "1px solid var(--accent-border)",
    borderBottomRightRadius: 4,
  },
  aiBubble: {
    background: "var(--bg-surface)", border: "1px solid var(--border)",
    borderBottomLeftRadius: 4, boxShadow: "var(--shadow-sm)",
  },
  errorBubble: { background: "var(--error-bg)", border: "1px solid var(--error)" },
  bubbleAgent: {
    fontSize: 9, letterSpacing: "0.1em", textTransform: "uppercase",
    color: "var(--text-faint)", marginBottom: 5,
    fontFamily: "var(--font-mono)",
  },
  bubbleText: {
    fontSize: 14, color: "var(--text-primary)",
    lineHeight: 1.65, fontFamily: "var(--font-sans)",
  },
  pdfLink: {
    display: "inline-block", marginTop: 10, fontSize: 11,
    color: "var(--accent)", textDecoration: "none",
    fontFamily: "var(--font-mono)",
  },
  inlineCode: {
    background: "var(--bg-code)", borderRadius: 4,
    padding: "1px 5px", fontSize: "0.88em",
    fontFamily: "var(--font-mono)", color: "var(--info)",
  },
  streamingDots: { display: "flex", gap: 4, alignItems: "center" },
  dot3: {
    width: 6, height: 6, borderRadius: "50%", background: "var(--text-muted)",
    display: "inline-block", animation: "bounce 1s infinite",
  },

  inputArea: {
    display: "flex", gap: 10, alignItems: "flex-end",
    padding: "12px 20px 4px",
    borderTop: "1px solid var(--border)",
    background: "var(--bg-page)",
  },
  textarea: {
    flex: 1, resize: "none", minHeight: 44, maxHeight: 140,
    background: "var(--bg-input)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-md)", padding: "11px 14px",
    fontSize: 14, color: "var(--text-primary)",
    fontFamily: "var(--font-sans)", outline: "none",
    lineHeight: 1.5, transition: "border-color 0.15s",
  },
  sendBtn: {
    background: "var(--accent)", color: "#fff",
    border: "none", borderRadius: "var(--radius-md)",
    padding: "11px 18px", fontSize: 13, fontWeight: 600,
    cursor: "pointer", whiteSpace: "nowrap",
    fontFamily: "var(--font-sans)", transition: "opacity 0.15s",
  },
  inputHint: {
    fontSize: 10, color: "var(--text-faint)",
    padding: "4px 20px 10px",
    fontFamily: "var(--font-mono)",
  },

  welcome: {
    flex: 1, display: "flex", flexDirection: "column",
    alignItems: "center", justifyContent: "center",
    textAlign: "center", padding: "40px 20px", gap: 14,
    maxWidth: 560, margin: "0 auto", width: "100%",
  },
  welcomeIcon: { fontSize: 36, color: "var(--accent)", opacity: 0.8 },
  welcomeTitle: {
    fontFamily: "var(--font-serif)", fontSize: 22,
    fontWeight: 400, color: "var(--text-primary)",
  },
  welcomeDesc: {
    fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.7,
  },
  exampleGrid: {
    display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8,
    width: "100%", marginTop: 8,
  },
  exampleBtn: {
    background: "var(--bg-surface)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-md)", padding: "10px 12px",
    fontSize: 11, color: "var(--text-secondary)", cursor: "pointer",
    textAlign: "left", lineHeight: 1.5, transition: "all 0.15s",
    fontFamily: "var(--font-sans)",
  },
};