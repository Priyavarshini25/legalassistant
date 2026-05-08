/**
 * components/ChatBubble.jsx
 * =========================
 * Renders a single message in the chat panel.
 *
 * Supports three visual variants:
 *   - "user"       : Right-aligned amber bubble
 *   - "assistant"  : Left-aligned dark response with markdown-like rendering
 *   - "system"     : Centred status/info pill
 *
 * Props:
 *   message : { role, content, agent_label?, timestamp? }
 */

import { memo } from "react";

// Minimal markdown renderer (bold, inline code, newlines)
function renderMarkdown(text) {
  if (!text) return null;
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i} style={styles.bold}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={i} style={styles.inlineCode}>{part.slice(1, -1)}</code>;
    }
    // Convert newlines to <br>
    return part.split("\n").map((line, j, arr) => (
      <span key={`${i}-${j}`}>
        {line}
        {j < arr.length - 1 && <br />}
      </span>
    ));
  });
}

function formatTime(ts) {
  if (!ts) return "";
  const d = typeof ts === "string" ? new Date(ts) : ts;
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

const ChatBubble = memo(function ChatBubble({ message }) {
  const { role, content, agent_label, timestamp } = message;

  if (role === "system") {
    return (
      <div style={styles.systemRow}>
        <span style={styles.systemPill}>{content}</span>
      </div>
    );
  }

  const isUser = role === "user";

  return (
    <div style={styles.row(isUser)}>
      {/* Avatar */}
      {!isUser && (
        <div style={styles.avatar}>
          <span style={styles.avatarIcon}>⚖</span>
        </div>
      )}

      <div style={styles.bubbleWrapper(isUser)}>
        {/* Agent label for assistant messages */}
        {!isUser && (
          <span style={styles.agentLabel}>
            {agent_label || "Legal AI"}
          </span>
        )}

        {/* Bubble */}
        <div style={styles.bubble(isUser)}>
          <p style={styles.text(isUser)}>{renderMarkdown(content)}</p>
          
          {/* NEW: The PDF Download Button! */}
          {pdfPath && (
            <div style={{ marginTop: 12, marginBottom: 4 }}>
              <a 
                href={`${BASE_URL}/files/${pdfPath}`} 
                download 
                style={styles.pdfButton}
              >
                📄 Download Form PDF
              </a>
            </div>
          )}
        </div>

        {/* Timestamp */}
        {timestamp && (
          <span style={styles.timestamp(isUser)}>{formatTime(timestamp)}</span>
        )}
      </div>

      {/* User avatar */}
      {isUser && (
        <div style={styles.userAvatar}>
          <span>U</span>
        </div>
      )}
    </div>
  );
});

export default ChatBubble;

// ===========================================================================
// Styles
// ===========================================================================

const styles = {
  row: (isUser) => ({
    display: "flex",
    justifyContent: isUser ? "flex-end" : "flex-start",
    alignItems: "flex-end",
    gap: 10,
    animation: "fadeSlideIn 0.25s ease",
  }),
  // ... existing styles ...

  inlineCode: {
    background: "#1A1A1A",
    border: "1px solid #2A2A2A",
    borderRadius: 4,
    padding: "1px 5px",
    fontSize: "0.88em",
    color: "#7EB8F7",
    fontFamily: "'IBM Plex Mono', monospace",
  },

  // NEW: PDF Button styling to match the dark theme
  pdfButton: {
    display: "inline-block",
    padding: "8px 12px",
    background: "linear-gradient(135deg, #1A1A1A, #242424)",
    border: "1px solid #D4A85366",
    borderRadius: "6px",
    color: "#D4A853",
    fontSize: "12px",
    fontWeight: "bold",
    textDecoration: "none",
    fontFamily: "'Inter', 'Segoe UI', sans-serif",
    cursor: "pointer",
    boxShadow: "0 2px 6px rgba(0,0,0,0.4)",
  },

  

  avatar: {
    width: 32,
    height: 32,
    borderRadius: "50%",
    background: "linear-gradient(135deg, #1a2a1a, #2a3a2a)",
    border: "1px solid #2ECC7144",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    flexShrink: 0,
  },
  avatarIcon: {
    fontSize: 14,
    filter: "grayscale(0.3)",
  },

  userAvatar: {
    width: 32,
    height: 32,
    borderRadius: "50%",
    background: "linear-gradient(135deg, #2a1e0a, #3a2e1a)",
    border: "1px solid #D4A85344",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    flexShrink: 0,
    fontSize: 12,
    fontWeight: 700,
    color: "#D4A853",
    fontFamily: "'IBM Plex Mono', monospace",
  },

  bubbleWrapper: (isUser) => ({
    display: "flex",
    flexDirection: "column",
    alignItems: isUser ? "flex-end" : "flex-start",
    maxWidth: "72%",
    gap: 3,
  }),

  agentLabel: {
    fontSize: 9,
    letterSpacing: "0.12em",
    color: "#444",
    textTransform: "uppercase",
    paddingLeft: 2,
    fontFamily: "'IBM Plex Mono', monospace",
  },

  bubble: (isUser) => ({
    padding: "11px 15px",
    borderRadius: isUser ? "16px 16px 4px 16px" : "4px 16px 16px 16px",
    background: isUser
      ? "linear-gradient(135deg, #2C1E06, #3D2A0A)"
      : "#161616",
    border: isUser
      ? "1px solid #D4A85344"
      : "1px solid #1E1E1E",
    boxShadow: isUser
      ? "0 2px 12px rgba(212,168,83,0.08)"
      : "0 2px 8px rgba(0,0,0,0.3)",
  }),

  text: (isUser) => ({
    margin: 0,
    fontSize: 13,
    lineHeight: 1.65,
    color: isUser ? "#EAD5A0" : "#D0D0D0",
    fontFamily: isUser
      ? "'Crimson Pro', 'Georgia', serif"
      : "'Inter', 'Segoe UI', sans-serif",
  }),

  timestamp: (isUser) => ({
    fontSize: 9,
    color: "#333",
    paddingRight: isUser ? 2 : 0,
    paddingLeft: isUser ? 0 : 2,
    fontFamily: "'IBM Plex Mono', monospace",
  }),

  bold: {
    fontWeight: 700,
    color: "#E8C878",
  },

  inlineCode: {
    background: "#1A1A1A",
    border: "1px solid #2A2A2A",
    borderRadius: 4,
    padding: "1px 5px",
    fontSize: "0.88em",
    color: "#7EB8F7",
    fontFamily: "'IBM Plex Mono', monospace",
  },

  systemRow: {
    display: "flex",
    justifyContent: "center",
    padding: "4px 0",
  },
  systemPill: {
    fontSize: 10,
    color: "#444",
    background: "#111",
    border: "1px solid #1E1E1E",
    borderRadius: 20,
    padding: "3px 12px",
    letterSpacing: "0.06em",
    fontFamily: "'IBM Plex Mono', monospace",
  },
};