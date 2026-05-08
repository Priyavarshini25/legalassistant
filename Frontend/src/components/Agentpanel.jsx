/**
 * components/AgentPanel.jsx
 * =========================
 * Agent execution visualizer — structured, readable, clear.
 *
 * Displays in fixed order:
 *   1. Query  — original + resolved query
 *   2. Plan   — all steps shown before any execute (plan_shown event)
 *   3. Execution log — per-agent entries, each with distinct visual style:
 *        Retriever  → shows search query + retrieved chunk titles
 *        CRAG       → shows pass/fail with reason
 *        Extractor  → shows which clauses were kept
 *        Drafter    → shows form name + missing fields
 *        Comparator → shows provision title
 *        Synthesiser → "writing response..."
 *        Reviewer   → APPROVED / REJECTED with reason
 *
 * Props:
 *   resolvedQuery  : string | null
 *   rawQuery       : string | null
 *   planSteps      : PlanStep[]
 *   agentThoughts  : { agent, content, role }[]
 *   isStreaming    : boolean
 */

import { useRef, useEffect, useState } from "react";

// ── Metadata ────────────────────────────────────────────────────────────────

const AGENT_META = {
  Router:      { color: "#6E6A62", bg: "var(--bg-hover)",    label: "Router"      },
  Planner:     { color: "#8B5E3C", bg: "var(--accent-light)", label: "Planner"    },
  Retriever:   { color: "#2A5F8F", bg: "var(--info-bg)",      label: "Retriever"  },
  "CRAG":      { color: "#B8860B", bg: "var(--warning-bg)",   label: "CRAG Grader"},
  Extractor:   { color: "#B8860B", bg: "var(--warning-bg)",   label: "Extractor"  },
  Drafter:     { color: "#8B5E3C", bg: "var(--accent-light)", label: "Drafter"    },
  Comparator:  { color: "#2D7A4F", bg: "var(--success-bg)",   label: "Comparator" },
  Compliance:  { color: "#2D7A4F", bg: "var(--success-bg)",   label: "Compliance" },
  Synthesiser: { color: "#2D7A4F", bg: "var(--success-bg)",   label: "Synthesiser"},
  Reviewer:    { color: "#B03030", bg: "var(--error-bg)",     label: "Reviewer"   },
  ConvoAgent:  { color: "#6E6A62", bg: "var(--bg-hover)",    label: "Conversational"},
};

const TOOL_META = {
  retrieve:   { label: "Retrieve law" },
  compare:    { label: "Compare codes" },
  draft:      { label: "Draft form" },
  clarify:    { label: "Clarify fields" },
  synthesise: { label: "Synthesise" },
};

const STATUS_STYLE = {
  pending:     { color: "var(--text-faint)",  bg: "var(--bg-hover)",   dot: "○" },
  in_progress: { color: "var(--warning)",      bg: "var(--warning-bg)", dot: "◉" },
  complete:    { color: "var(--success)",      bg: "var(--success-bg)", dot: "●" },
  failed:      { color: "var(--error)",        bg: "var(--error-bg)",   dot: "✕" },
};

// ── Main component ───────────────────────────────────────────────────────────

export default function AgentPanel({ rawQuery, resolvedQuery, planSteps = [], agentThoughts = [], isStreaming }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [agentThoughts]);

  const completed = planSteps.filter(s => s.status === "complete").length;
  const progress  = planSteps.length > 0 ? (completed / planSteps.length) * 100 : 0;
  const hasContent = rawQuery || planSteps.length > 0 || agentThoughts.length > 0;

  return (
    <div style={s.panel}>
      {/* Header */}
      <div style={s.header}>
        <div style={s.headerLeft}>
          <span style={{
            ...s.liveDot,
            background: isStreaming ? "var(--success)" : "var(--text-faint)",
            animation: isStreaming ? "pulse 1.5s infinite" : "none",
          }} />
          <span style={s.headerTitle}>Agent pipeline</span>
        </div>
        {planSteps.length > 0 && (
          <span style={s.headerCount}>{completed}/{planSteps.length} steps</span>
        )}
      </div>

      <div style={s.body}>
        {!hasContent ? (
          <EmptyState />
        ) : (
          <>
            {/* ── Section 1: Query ── */}
            {(rawQuery || resolvedQuery) && (
              <PanelSection label="Query">
                {rawQuery && rawQuery !== resolvedQuery && (
                  <div style={s.queryRow}>
                    <span style={s.queryLabel}>Original</span>
                    <span style={s.queryText}>{rawQuery}</span>
                  </div>
                )}
                {resolvedQuery && (
                  <div style={s.queryRow}>
                    <span style={s.queryLabel}>Resolved</span>
                    <span style={{ ...s.queryText, color: "var(--text-primary)" }}>
                      {resolvedQuery}
                    </span>
                  </div>
                )}
              </PanelSection>
            )}

            {/* ── Section 2: Full plan (shown before any step runs) ── */}
            {planSteps.length > 0 && (
              <PanelSection label="Action plan">
                <div style={s.progressBar}>
                  <div style={{ ...s.progressFill, width: `${progress}%` }} />
                </div>
                <div style={s.stepList}>
                  {planSteps.map(step => <StepRow key={step.step_id} step={step} />)}
                </div>
              </PanelSection>
            )}

            {/* ── Section 3: Execution log ── */}
            {agentThoughts.length > 0 && (
              <PanelSection label="Execution log">
                <div style={s.thoughtList}>
                  {agentThoughts.map((t, i) => (
                    <ThoughtEntry key={i} thought={t} index={i} />
                  ))}
                  {isStreaming && <LiveDots />}
                </div>
              </PanelSection>
            )}

            <div ref={bottomRef} />
          </>
        )}
      </div>
    </div>
  );
}

// ── Sub-components ───────────────────────────────────────────────────────────

function PanelSection({ label, children }) {
  return (
    <div style={s.section}>
      <div style={s.sectionLabel}>{label}</div>
      {children}
    </div>
  );
}

function StepRow({ step }) {
  const status  = STATUS_STYLE[step.status] || STATUS_STYLE.pending;
  const tool    = TOOL_META[step.tool_hint] || { label: step.tool_hint };
  const isLive  = step.status === "in_progress";

  return (
    <div style={{
      ...s.stepRow,
      background: isLive ? "var(--accent-light)" : "var(--bg-surface)",
      borderColor: isLive ? "var(--accent-border)" : "var(--border)",
      opacity: step.status === "pending" ? 0.5 : 1,
    }}>
      {/* Left: step number + status dot */}
      <div style={s.stepLeft}>
        <span style={{ ...s.stepNum, color: status.color }}>{step.step_id + 1}</span>
        <span style={{ color: status.color, fontSize: 11 }}>{status.dot}</span>
      </div>

      {/* Middle: description + meta */}
      <div style={s.stepMiddle}>
        <div style={s.stepDesc}>{step.description}</div>
        <div style={s.stepMeta}>
          <span style={s.stepTag}>{tool.label}</span>
          {step.collection && <span style={s.stepTag}>{step.collection}</span>}
          {step.needs_case_law && <span style={{ ...s.stepTag, color: "var(--info)" }}>+case law</span>}
        </div>
        {step.result_summary && step.status === "complete" && (
          <div style={s.stepResult}>{step.result_summary}</div>
        )}
      </div>

      {/* Right: status badge */}
      <div style={{ ...s.badge, color: status.color, background: status.bg }}>
        {isLive && <span style={s.spinner} />}
        {step.status === "pending" ? "Pending"
          : step.status === "in_progress" ? "Running"
          : step.status === "complete" ? "Done"
          : "Failed"}
      </div>
    </div>
  );
}

function ThoughtEntry({ thought, index }) {
  const [expanded, setExpanded] = useState(true);
  const meta = AGENT_META[thought.agent] || { color: "var(--text-muted)", bg: "var(--bg-hover)", label: thought.agent };
  const isReviewer = thought.agent === "Reviewer";
  const isApproved = isReviewer && thought.content.toLowerCase().includes("approved");
  const isRejected = isReviewer && thought.content.toLowerCase().includes("rejected");

  // Special border for reviewer outcomes
  const borderColor = isApproved ? "var(--success)"
    : isRejected ? "var(--error)"
    : meta.color;

  return (
    <div style={{
      ...s.thought,
      borderLeft: `3px solid ${borderColor}`,
      background: meta.bg,
      animation: "fadeIn 0.25s ease both",
      animationDelay: `${Math.min(index * 0.03, 0.4)}s`,
    }}>
      {/* Agent label row */}
      <div style={s.thoughtHeader} onClick={() => setExpanded(!expanded)}>
        <span style={{ ...s.agentLabel, color: meta.color }}>{meta.label}</span>
        {isApproved && <span style={s.pill("var(--success)", "var(--success-bg)")}>Approved</span>}
        {isRejected && <span style={s.pill("var(--error)", "var(--error-bg)")}>Rejected</span>}
        {thought.role === "thinking" && <span style={s.pill("var(--text-muted)", "var(--bg-hover)")}>thinking</span>}
        <span style={s.expandToggle}>{expanded ? "▴" : "▾"}</span>
      </div>

      {/* Content — parsed for special formatting */}
      {expanded && (
        <div style={s.thoughtBody}>
          <ParsedThought content={thought.content} agent={thought.agent} />
        </div>
      )}
    </div>
  );
}

function ParsedThought({ content, agent }) {
  if (!content) return null;
  const lines = content.split("\n").filter(l => l.trim());

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
      {lines.map((line, i) => {
        // Section headers like "[EPF Act — Section 14B]"
        if (line.match(/^\[.+—.+\]$/) || line.match(/^\[.+\]$/)) {
          return <div key={i} style={s.chunkHeader}>{line}</div>;
        }
        // Chunk labels: "• Case name (year) — court"
        if (line.startsWith("•")) {
          return <div key={i} style={s.chunkItem}>{line}</div>;
        }
        // Search query lines
        if (line.startsWith("→")) {
          return <div key={i} style={s.searchQuery}>{line}</div>;
        }
        // Warning/error lines
        if (line.includes("REJECTED") || line.includes("FAIL") || line.includes("missing")) {
          return <div key={i} style={{ ...s.line, color: "var(--error)" }}>{line}</div>;
        }
        // Success lines
        if (line.includes("APPROVED") || line.includes("verified") || line.includes("complete")) {
          return <div key={i} style={{ ...s.line, color: "var(--success)" }}>{line}</div>;
        }
        return <div key={i} style={s.line}>{line}</div>;
      })}
    </div>
  );
}

function LiveDots() {
  return (
    <div style={s.liveDotRow}>
      {[0, 1, 2].map(i => (
        <span key={i} style={{
          ...s.dot, animation: "bounce 1.2s infinite",
          animationDelay: `${i * 0.2}s`,
        }} />
      ))}
    </div>
  );
}

function EmptyState() {
  return (
    <div style={s.empty}>
      <div style={s.emptyIcon}>⚖</div>
      <div style={s.emptyText}>
        The agent pipeline will appear here as your query is processed.
        You'll see the plan, retrieved chunks, and verification steps in real time.
      </div>
    </div>
  );
}

// ── Styles ───────────────────────────────────────────────────────────────────

const s = {
  panel: {
    width: 380, flexShrink: 0, height: "100%",
    background: "var(--bg-surface)", borderLeft: "1px solid var(--border)",
    display: "flex", flexDirection: "column",
    fontFamily: "var(--font-mono)",
  },
  header: {
    display: "flex", alignItems: "center", justifyContent: "space-between",
    padding: "11px 14px", borderBottom: "1px solid var(--border)",
    position: "sticky", top: 0, background: "var(--bg-surface)", zIndex: 5,
  },
  headerLeft:  { display: "flex", alignItems: "center", gap: 8 },
  liveDot:     { width: 7, height: 7, borderRadius: "50%" },
  headerTitle: { fontSize: 10, letterSpacing: "0.12em", textTransform: "uppercase", color: "var(--text-muted)" },
  headerCount: { fontSize: 10, color: "var(--text-muted)" },

  body: { flex: 1, overflowY: "auto", paddingBottom: 16 },

  section: { padding: "12px 12px 0" },
  sectionLabel: {
    fontSize: 9, letterSpacing: "0.16em", textTransform: "uppercase",
    color: "var(--text-faint)", marginBottom: 7,
  },

  queryRow: { display: "flex", gap: 8, marginBottom: 4, alignItems: "flex-start" },
  queryLabel: { fontSize: 9, color: "var(--text-faint)", flexShrink: 0, paddingTop: 1 },
  queryText: {
    fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.5,
    background: "var(--bg-elevated)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-sm)", padding: "6px 8px", flex: 1,
  },

  progressBar: {
    height: 2, background: "var(--bg-hover)", borderRadius: 1,
    overflow: "hidden", marginBottom: 8,
  },
  progressFill: {
    height: "100%",
    background: "linear-gradient(90deg, var(--accent), var(--success))",
    borderRadius: 1, transition: "width 0.5s ease",
  },

  stepList: { display: "flex", flexDirection: "column", gap: 5 },
  stepRow: {
    display: "flex", alignItems: "flex-start", gap: 8,
    border: "1px solid", borderRadius: "var(--radius-sm)",
    padding: "8px 10px", transition: "all 0.2s",
  },
  stepLeft: { display: "flex", flexDirection: "column", alignItems: "center", gap: 2, flexShrink: 0, paddingTop: 1 },
  stepNum: { fontSize: 9, fontWeight: 700 },
  stepMiddle: { flex: 1, minWidth: 0 },
  stepDesc: { fontSize: 11, color: "var(--text-primary)", lineHeight: 1.4, marginBottom: 3 },
  stepMeta: { display: "flex", gap: 4, flexWrap: "wrap" },
  stepTag: {
    fontSize: 8, color: "var(--text-muted)", background: "var(--bg-page)",
    border: "1px solid var(--border)", borderRadius: 10, padding: "1px 5px",
  },
  stepResult: {
    fontSize: 10, color: "var(--success)", marginTop: 4,
    lineHeight: 1.4, fontStyle: "italic",
  },
  badge: {
    fontSize: 9, padding: "2px 6px", borderRadius: 10, flexShrink: 0,
    fontWeight: 600, letterSpacing: "0.04em",
    display: "flex", alignItems: "center", gap: 4,
  },
  spinner: {
    width: 6, height: 6, border: "1px solid currentColor",
    borderTopColor: "transparent", borderRadius: "50%",
    animation: "spin 0.7s linear infinite", display: "inline-block",
  },

  thoughtList: { display: "flex", flexDirection: "column", gap: 6 },
  thought: {
    borderRadius: "0 var(--radius-sm) var(--radius-sm) 0",
    padding: "8px 10px", cursor: "default",
  },
  thoughtHeader: {
    display: "flex", alignItems: "center", gap: 6,
    marginBottom: 4, cursor: "pointer", userSelect: "none",
  },
  agentLabel: { fontSize: 9, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase" },
  pill: (color, bg) => ({
    fontSize: 8, color, background: bg,
    borderRadius: 10, padding: "1px 6px",
  }),
  expandToggle: { marginLeft: "auto", fontSize: 9, color: "var(--text-faint)" },

  thoughtBody: { display: "flex", flexDirection: "column", gap: 2 },
  line: { fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.5 },
  chunkHeader: {
    fontSize: 10, color: "var(--accent)", fontWeight: 700,
    marginTop: 4, borderTop: "1px solid var(--border)", paddingTop: 4,
  },
  chunkItem: { fontSize: 11, color: "var(--info)", lineHeight: 1.4, paddingLeft: 8 },
  searchQuery: { fontSize: 11, color: "var(--text-muted)", fontStyle: "italic" },

  liveDotRow: { display: "flex", gap: 5, padding: "6px 10px", alignItems: "center" },
  dot: { width: 5, height: 5, borderRadius: "50%", background: "var(--accent)", display: "inline-block" },

  empty: {
    display: "flex", flexDirection: "column",
    alignItems: "center", justifyContent: "center",
    padding: "60px 20px", gap: 12, opacity: 0.35, textAlign: "center",
  },
  emptyIcon: { fontSize: 28, color: "var(--accent)" },
  emptyText: { fontSize: 11, color: "var(--text-muted)", lineHeight: 1.7 },
};