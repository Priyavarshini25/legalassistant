/**
 * components/ThinkingPanel.jsx
 * =============================
 * Slides in from the right side of the chat, like Gemini's thinking drawer.
 * Shows:
 *   - Live streaming agent thoughts (with agent colour coding)
 *   - Plan steps with real-time status badges
 *   - A close button
 *
 * The panel is purely visual — all state flows down from Dashboard.
 */

import { useEffect, useRef } from "react";

const AGENT_STYLES = {
  Planner:     { color: "#7c3aed", bg: "#faf5ff", border: "#e9d5ff" },
  Retriever:   { color: "#1d4ed8", bg: "#eff6ff", border: "#bfdbfe" },
  Comparator:  { color: "#0f766e", bg: "#f0fdfa", border: "#99f6e4" },
  Drafter:     { color: "#6d28d9", bg: "#f5f3ff", border: "#ddd6fe" },
  Clarifier:   { color: "#c2410c", bg: "#fff7ed", border: "#fed7aa" },
  Synthesiser: { color: "#1a7f4b", bg: "#f0fdf4", border: "#86efac" },
  Reviewer:    { color: "#b91c1c", bg: "#fef2f2", border: "#fecaca" },
};

const HINT_LABELS = {
  retrieve:   { label: "Retrieve",   color: "#1d4ed8", bg: "#eff6ff" },
  compare:    { label: "Compare",    color: "#0f766e", bg: "#f0fdfa" },
  draft:      { label: "Draft",      color: "#7c3aed", bg: "#faf5ff" },
  clarify:    { label: "Clarify",    color: "#c2410c", bg: "#fff7ed" },
  synthesise: { label: "Synthesise", color: "#1a7f4b", bg: "#f0fdf4" },
};

export default function ThinkingPanel({ items, planSteps, isStreaming, onClose }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [items]);

  const done = planSteps.filter(s => s.status === "complete").length;
  const progress = planSteps.length > 0 ? (done / planSteps.length) * 100 : 0;

  return (
    <div style={s.panel}>
      {/* Panel header */}
      <div style={s.header}>
        <div style={s.headerLeft}>
          <div style={s.headerIcon(isStreaming)}>
            <BrainSvg active={isStreaming} />
          </div>
          <div>
            <p style={s.headerTitle}>Agent thinking</p>
            {isStreaming && <p style={s.headerSub}>Processing your query…</p>}
            {!isStreaming && items.length > 0 && <p style={s.headerSub}>Completed</p>}
          </div>
        </div>
        <button style={s.closeBtn} onClick={onClose} title="Close thinking panel">
          <CloseIcon />
        </button>
      </div>

      <div style={s.body}>

        {/* Plan steps */}
        {planSteps.length > 0 && (
          <div style={s.section}>
            <p style={s.sectionLabel}>Action plan</p>

            {/* Progress bar */}
            <div style={s.progressTrack}>
              <div style={{ ...s.progressFill, width: `${progress}%` }} />
            </div>

            <div style={s.stepList}>
              {planSteps.map(step => {
                const hint = HINT_LABELS[step.tool_hint] || HINT_LABELS.retrieve;
                return (
                  <div key={step.step_id} style={s.stepRow(step.status)}>
                    <StepIcon status={step.status} />
                    <div style={s.stepContent}>
                      <span style={s.stepDesc}>{step.description}</span>
                      {step.collection_hint && (
                        <span style={s.collBadge}>{step.collection_hint}</span>
                      )}
                    </div>
                    <span style={{ ...s.hintBadge, background: hint.bg, color: hint.color }}>
                      {hint.label}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Agent thoughts */}
        {items.length > 0 && (
          <div style={s.section}>
            <p style={s.sectionLabel}>Agent log</p>
            <div style={s.thoughtList}>
              {items.map(item => {
                const style = AGENT_STYLES[item.agent] || AGENT_STYLES.Planner;
                return (
                  <div key={item.id} style={{ ...s.thoughtCard, background: style.bg, borderColor: style.border, animation: "slideIn 0.25s ease" }}>
                    <span style={{ ...s.agentTag, color: style.color }}>{item.agent}</span>
                    <p style={s.thoughtText}>{item.content}</p>
                  </div>
                );
              })}

              {/* Live cursor */}
              {isStreaming && (
                <div style={s.liveCursor}>
                  <span style={s.cursorDot(0)} />
                  <span style={s.cursorDot(1)} />
                  <span style={s.cursorDot(2)} />
                  <span style={s.cursorLabel}>Agents working…</span>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          </div>
        )}

        {/* Empty state */}
        {items.length === 0 && planSteps.length === 0 && (
          <div style={s.empty}>
            <p style={s.emptyText}>Agent thoughts will appear here as your query is processed.</p>
          </div>
        )}
      </div>
    </div>
  );
}

// ── Sub-components ─────────────────────────────────────────────────────────

function StepIcon({ status }) {
  if (status === "complete")    return <span style={s.stepIconDone}>✓</span>;
  if (status === "in_progress") return <span style={s.stepIconActive} />;
  if (status === "failed")      return <span style={s.stepIconFail}>✗</span>;
  return <span style={s.stepIconPending} />;
}

const BrainSvg = ({ active }) => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
    stroke={active ? "#1a7f4b" : "#6b7280"} strokeWidth="2">
    <path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96-.46 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 1.98-3A2.5 2.5 0 0 1 9.5 2Z"/>
    <path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96-.46 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-1.98-3A2.5 2.5 0 0 0 14.5 2Z"/>
  </svg>
);

const CloseIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
  </svg>
);

// ===========================================================================
// Styles
// ===========================================================================

const s = {
  panel: {
    width: 360, minWidth: 360, height: "100%",
    background: "#fafafa", borderLeft: "1px solid #e5e7eb",
    display: "flex", flexDirection: "column",
    animation: "slideIn 0.25s ease",
    overflow: "hidden",
  },
  header: {
    display: "flex", alignItems: "center", justifyContent: "space-between",
    padding: "14px 16px", borderBottom: "1px solid #e5e7eb",
    background: "#ffffff", flexShrink: 0,
  },
  headerLeft: { display: "flex", alignItems: "center", gap: 10 },
  headerIcon: (active) => ({
    width: 32, height: 32, borderRadius: 8,
    background: active ? "#f0fdf4" : "#f9fafb",
    border: `1px solid ${active ? "#86efac" : "#e5e7eb"}`,
    display: "flex", alignItems: "center", justifyContent: "center",
    transition: "all 0.3s",
  }),
  headerTitle: {
    margin: 0, fontSize: 13, fontWeight: 600, color: "#111827",
  },
  headerSub: {
    margin: 0, fontSize: 11, color: "#9ca3af", marginTop: 1,
  },
  closeBtn: {
    background: "none", border: "none", cursor: "pointer",
    color: "#9ca3af", padding: 4, borderRadius: 6,
    display: "flex", alignItems: "center",
    transition: "color 0.15s",
  },
  body: {
    flex: 1, overflowY: "auto", padding: "14px 14px",
    display: "flex", flexDirection: "column", gap: 16,
  },
  section: {},
  sectionLabel: {
    fontSize: 10, fontWeight: 700, letterSpacing: "0.08em",
    color: "#9ca3af", textTransform: "uppercase",
    margin: "0 0 10px 0",
  },

  // Progress bar
  progressTrack: {
    height: 3, background: "#e5e7eb", borderRadius: 2,
    overflow: "hidden", marginBottom: 10,
  },
  progressFill: {
    height: "100%",
    background: "linear-gradient(90deg, #1a7f4b, #059669)",
    borderRadius: 2, transition: "width 0.5s ease",
  },

  // Step rows
  stepList: { display: "flex", flexDirection: "column", gap: 6 },
  stepRow: (status) => ({
    display: "flex", alignItems: "flex-start", gap: 8,
    padding: "8px 10px",
    background: status === "complete" ? "#f0fdf4"
      : status === "in_progress" ? "#fffbeb" : "#ffffff",
    border: `1px solid ${
      status === "complete" ? "#bbf7d0"
      : status === "in_progress" ? "#fde68a" : "#f3f4f6"}`,
    borderRadius: 8,
    opacity: status === "pending" ? 0.55 : 1,
    transition: "all 0.3s ease",
  }),
  stepContent: { flex: 1, display: "flex", flexDirection: "column", gap: 3 },
  stepDesc: { fontSize: 11, color: "#374151", lineHeight: 1.5 },
  collBadge: {
    fontSize: 9, color: "#6b7280", background: "#f3f4f6",
    padding: "1px 6px", borderRadius: 6, display: "inline-block",
    fontFamily: "'JetBrains Mono', monospace",
  },
  hintBadge: {
    fontSize: 9, padding: "2px 6px", borderRadius: 8,
    fontWeight: 600, flexShrink: 0, letterSpacing: "0.03em",
  },

  // Step status icons
  stepIconDone:    { fontSize: 12, color: "#1a7f4b", minWidth: 14, marginTop: 1 },
  stepIconFail:    { fontSize: 12, color: "#b91c1c", minWidth: 14, marginTop: 1 },
  stepIconActive: {
    display: "inline-block", width: 10, height: 10,
    borderRadius: "50%", background: "#f59e0b",
    minWidth: 10, marginTop: 3,
    animation: "pulse 1.2s infinite",
  },
  stepIconPending: {
    display: "inline-block", width: 10, height: 10,
    borderRadius: "50%", border: "1.5px solid #d1d5db",
    minWidth: 10, marginTop: 3,
  },

  // Thought cards
  thoughtList: { display: "flex", flexDirection: "column", gap: 8 },
  thoughtCard: {
    border: "1px solid",
    borderRadius: 10, padding: "10px 12px",
  },
  agentTag: {
    fontSize: 9, fontWeight: 700, letterSpacing: "0.08em",
    textTransform: "uppercase", display: "block", marginBottom: 4,
  },
  thoughtText: {
    margin: 0, fontSize: 12, color: "#374151",
    lineHeight: 1.65, whiteSpace: "pre-wrap",
  },

  // Live cursor
  liveCursor: {
    display: "flex", alignItems: "center", gap: 5,
    padding: "8px 4px",
  },
  cursorDot: (i) => ({
    width: 6, height: 6, borderRadius: "50%",
    background: "#1a7f4b",
    animation: `bounce 1.2s ${i * 0.2}s infinite`,
  }),
  cursorLabel: { fontSize: 11, color: "#9ca3af", marginLeft: 4 },

  // Empty
  empty: {
    flex: 1, display: "flex", alignItems: "center",
    justifyContent: "center", padding: 24,
  },
  emptyText: {
    fontSize: 12, color: "#d1d5db", textAlign: "center",
    lineHeight: 1.6, margin: 0,
  },
};