/**
 * components/ChatMessage.jsx
 * ===========================
 * Renders a single chat message — user right, assistant left, error inline.
 * Clean Gemini/ChatGPT style: no bubbles for assistant, full-width prose.
 * User messages are right-aligned with a soft background pill.
 */

import { memo } from "react";

// Minimal inline renderer: **bold**, `code`, newlines
function renderContent(text) {
  if (!text) return null;
  const lines = text.split("\n");
  return lines.map((line, li) => {
    const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    const rendered = parts.map((part, pi) => {
      if (part.startsWith("**") && part.endsWith("**")) {
        return <strong key={pi} style={{ fontWeight: 600, color: "#111827" }}>{part.slice(2,-2)}</strong>;
      }
      if (part.startsWith("`") && part.endsWith("`")) {
        return (
          <code key={pi} style={{
            fontFamily: "'JetBrains Mono', monospace", fontSize: "0.85em",
            background: "#f3f4f6", padding: "1px 5px", borderRadius: 4,
            color: "#1d4ed8",
          }}>{part.slice(1,-1)}</code>
        );
      }
      return <span key={pi}>{part}</span>;
    });
    return (
      <span key={li}>
        {rendered}
        {li < lines.length - 1 && <br />}
      </span>
    );
  });
}

function formatTime(ts) {
  if (!ts) return "";
  try { return new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); }
  catch { return ""; }
}

const ChatMessage = memo(function ChatMessage({ message }) {
  const { role, content, timestamp } = message;

  if (role === "user") {
    return (
      <div style={s.userRow}>
        <div style={s.userBubble}>
          <p style={s.userText}>{content}</p>
        </div>
      </div>
    );
  }

  if (role === "error") {
    return (
      <div style={s.errorRow}>
        <span style={s.errorIcon}>⚠</span>
        <p style={s.errorText}>{content}</p>
      </div>
    );
  }

  // Assistant
  return (
    <div style={s.assistantRow}>
      <div style={s.assistantAvatar}>V</div>
      <div style={s.assistantBody}>
        <div style={s.assistantMeta}>
          <span style={s.assistantName}>Vaakil</span>
          {timestamp && <span style={s.timestamp}>{formatTime(timestamp)}</span>}
        </div>
        <div style={s.assistantContent}>
          <p style={s.assistantText}>{renderContent(content)}</p>
          
          {/* NEW: Render the Download Button if a PDF exists! */}
          {pdfPath && (
            <div style={{ marginTop: 12 }}>
              <a 
                href={`http://localhost:8000/files/${pdfPath}`} 
                download 
                style={s.pdfButton}
              >
                📄 Download Form PDF
              </a>
            </div>
          )}
          
        </div>
      </div>
    </div>
  );
});

export default ChatMessage;

// ===========================================================================
// Styles
// ===========================================================================

const s = {
  // ... existing styles ...
  
  assistantText: {
    margin: 0, fontSize: 14, color: "#1f2937",
    lineHeight: 1.75, fontFamily: "'Plus Jakarta Sans', sans-serif",
  },

  // NEW: Add this style for the PDF button
  pdfButton: {
    display: "inline-flex", 
    alignItems: "center", 
    padding: "8px 14px",
    background: "#f3f4f6", 
    border: "1px solid #d1d5db",
    borderRadius: "6px", 
    color: "#111827", 
    fontSize: "13px",
    fontWeight: 600, 
    textDecoration: "none",
    fontFamily: "'Plus Jakarta Sans', sans-serif",
    transition: "background 0.2s ease",
  },

  // Error
 
    // ...
  // User message
  userRow: {
    display: "flex", justifyContent: "flex-end",
    animation: "fadeIn 0.2s ease",
  },
  userBubble: {
    maxWidth: "72%", background: "#f3f4f6",
    borderRadius: "18px 18px 4px 18px",
    padding: "10px 16px",
  },
  userText: {
    margin: 0, fontSize: 14, color: "#111827",
    lineHeight: 1.6, fontFamily: "'Plus Jakarta Sans', sans-serif",
  },

  // Assistant message — flat, no bubble
  assistantRow: {
    display: "flex", gap: 12, alignItems: "flex-start",
    animation: "fadeIn 0.25s ease",
  },
  assistantAvatar: {
    width: 32, height: 32, borderRadius: "50%",
    background: "#1a7f4b", color: "#ffffff",
    display: "flex", alignItems: "center", justifyContent: "center",
    fontSize: 13, fontWeight: 700, flexShrink: 0, marginTop: 2,
    fontFamily: "'Playfair Display', Georgia, serif",
  },
  assistantBody: { flex: 1, minWidth: 0 },
  assistantMeta: {
    display: "flex", alignItems: "baseline", gap: 8, marginBottom: 6,
  },
  assistantName: {
    fontSize: 13, fontWeight: 600, color: "#111827",
    fontFamily: "'Playfair Display', Georgia, serif",
  },
  timestamp: { fontSize: 11, color: "#d1d5db" },
  assistantContent: {},
  assistantText: {
    margin: 0, fontSize: 14, color: "#1f2937",
    lineHeight: 1.75, fontFamily: "'Plus Jakarta Sans', sans-serif",
  },

  // Error
  errorRow: {
    display: "flex", alignItems: "center", gap: 8,
    background: "#fef2f2", border: "1px solid #fecaca",
    borderRadius: 10, padding: "10px 14px",
    animation: "fadeIn 0.2s ease",
  },
  errorIcon: { fontSize: 14, color: "#b91c1c", flexShrink: 0 },
  errorText: { margin: 0, fontSize: 13, color: "#b91c1c", lineHeight: 1.5 },
};