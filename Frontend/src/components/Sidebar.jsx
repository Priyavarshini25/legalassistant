/**
 * components/Sidebar.jsx
 * ======================
 * Left sidebar with chat history, new chat, delete, theme toggle.
 * Delete button appears on hover — same pattern as ChatGPT.
 *
 * Props:
 *   sessions        : [{session_id, title, updated_at}]
 *   activeSessionId : string
 *   onSelectSession : (id) => void
 *   onNewChat       : () => void
 *   onDeleteSession : (id) => void
 *   isLoading       : boolean
 */

import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useTheme } from "../context/ThemeContext";
import { logout } from "../services/apiClient";
import api from "../services/apiClient";

export default function Sidebar({
  sessions = [], activeSessionId,
  onSelectSession, onNewChat, onDeleteSession,
  isLoading,
}) {
  const { theme, toggle } = useTheme();
  const navigate          = useNavigate();
  const [hoveredId, setHoveredId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  function formatDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    const now = new Date();
    const diffDays = Math.floor((now - d) / 86400000);
    if (diffDays === 0) return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (diffDays === 1) return "Yesterday";
    if (diffDays < 7)  return d.toLocaleDateString([], { weekday: "short" });
    return d.toLocaleDateString([], { month: "short", day: "numeric" });
  }

  async function handleDelete(e, sessionId) {
    e.stopPropagation();   // don't also select the session
    if (!window.confirm("Delete this conversation? This cannot be undone.")) return;
    setDeletingId(sessionId);
    try {
      await api.delete(`/api/chat/sessions/${sessionId}`);
      onDeleteSession(sessionId);
    } catch (err) {
      console.error("Delete failed:", err);
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div style={s.sidebar}>
      {/* Brand */}
      <div style={s.brand} onClick={() => navigate("/")} title="Back to home">
        <span style={s.brandIcon}>⚖</span>
        <div>
          <div style={s.brandName}>LexAssist</div>
          <div style={s.brandSub}>Labour Law AI</div>
        </div>
      </div>

      {/* New chat */}
      <button onClick={onNewChat} style={s.newChatBtn}>
        <span style={s.newChatPlus}>+</span> New consultation
      </button>

      {/* Session list */}
      <div style={s.list}>
        {isLoading ? (
          <div style={s.loadingBlock}>
            {[1, 2, 3].map(i => (
              <div key={i} style={{ ...s.skeleton, width: `${60 + i * 12}%` }} />
            ))}
          </div>
        ) : sessions.length === 0 ? (
          <div style={s.empty}>No conversations yet</div>
        ) : (
          sessions.map(sess => {
            const active  = sess.session_id === activeSessionId;
            const hovered = hoveredId === sess.session_id;
            const deleting = deletingId === sess.session_id;
            return (
              <div
                key={sess.session_id}
                style={{
                  ...s.sessionItem,
                  background: active ? "var(--bg-active)" : hovered ? "var(--bg-hover)" : "none",
                }}
                onMouseEnter={() => setHoveredId(sess.session_id)}
                onMouseLeave={() => setHoveredId(null)}
                onClick={() => onSelectSession(sess.session_id)}
              >
                <div style={s.sessionContent}>
                  <div style={s.sessionTitle}>{sess.title || "Untitled"}</div>
                  <div style={s.sessionDate}>{formatDate(sess.updated_at)}</div>
                </div>

                {/* Delete button — visible on hover */}
                {(hovered || active) && (
                  <button
                    onClick={(e) => handleDelete(e, sess.session_id)}
                    style={s.deleteBtn}
                    title="Delete conversation"
                    disabled={deleting}
                  >
                    {deleting ? "…" : "✕"}
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Bottom controls */}
      <div style={s.bottom}>
        <button onClick={toggle} style={s.controlBtn}>
          <span>{theme === "dark" ? "☀" : "◑"}</span>
          <span>{theme === "dark" ? "Light mode" : "Dark mode"}</span>
        </button>
        <button onClick={() => logout()} style={s.controlBtn}>
          <span>⎋</span>
          <span>Sign out</span>
        </button>
      </div>
    </div>
  );
}

const s = {
  sidebar: {
    width: 240, flexShrink: 0, height: "100%",
    background: "var(--bg-sidebar)", borderRight: "1px solid var(--border)",
    display: "flex", flexDirection: "column", overflow: "hidden",
  },
  brand: {
    display: "flex", alignItems: "center", gap: 10,
    padding: "18px 16px 14px", cursor: "pointer",
    borderBottom: "1px solid var(--border)",
  },
  brandIcon: { fontSize: 20, color: "var(--accent)" },
  brandName: { fontFamily: "var(--font-serif)", fontSize: 15, fontWeight: 700, color: "var(--accent)" },
  brandSub:  { fontSize: 9, color: "var(--text-muted)", letterSpacing: "0.1em", textTransform: "uppercase" },

  newChatBtn: {
    margin: "10px 12px",
    display: "flex", alignItems: "center", gap: 8,
    background: "var(--accent-light)", border: "1px solid var(--accent-border)",
    borderRadius: "var(--radius-sm)", color: "var(--accent)",
    fontSize: 13, fontWeight: 600, padding: "9px 14px",
    cursor: "pointer", fontFamily: "var(--font-sans)", width: "calc(100% - 24px)",
  },
  newChatPlus: { fontSize: 16, lineHeight: 1 },

  list: { flex: 1, overflowY: "auto", padding: "4px 6px" },

  sessionItem: {
    display: "flex", alignItems: "center", gap: 4,
    borderRadius: "var(--radius-sm)", padding: "8px 8px",
    cursor: "pointer", transition: "background 0.12s",
    marginBottom: 2, position: "relative",
  },
  sessionContent: { flex: 1, minWidth: 0 },
  sessionTitle: {
    fontSize: 12, color: "var(--text-primary)",
    overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
    display: "block", fontFamily: "var(--font-sans)",
  },
  sessionDate: {
    fontSize: 10, color: "var(--text-muted)",
    fontFamily: "var(--font-mono)", marginTop: 2,
  },
  deleteBtn: {
    flexShrink: 0, width: 22, height: 22,
    background: "var(--bg-hover)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-sm)", color: "var(--text-muted)",
    fontSize: 10, cursor: "pointer", display: "flex",
    alignItems: "center", justifyContent: "center",
    transition: "all 0.12s",
  },

  empty: { fontSize: 12, color: "var(--text-muted)", textAlign: "center", padding: "24px 12px" },
  loadingBlock: { display: "flex", flexDirection: "column", gap: 6, padding: "6px 2px" },
  skeleton: {
    height: 30, background: "var(--bg-hover)",
    borderRadius: "var(--radius-sm)",
    animation: "shimmer 1.4s linear infinite",
    backgroundImage: "linear-gradient(90deg, var(--bg-hover) 0%, var(--bg-active) 50%, var(--bg-hover) 100%)",
    backgroundSize: "400px 100%",
  },

  bottom: {
    borderTop: "1px solid var(--border)", padding: "8px",
    display: "flex", flexDirection: "column", gap: 2,
  },
  controlBtn: {
    display: "flex", alignItems: "center", gap: 10,
    background: "none", border: "none", borderRadius: "var(--radius-sm)",
    color: "var(--text-muted)", fontSize: 12,
    padding: "8px 10px", cursor: "pointer", width: "100%",
    fontFamily: "var(--font-sans)", transition: "background 0.12s",
  },
};