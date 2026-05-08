/**
 * pages/LandingPage.jsx
 * =====================
 * Project dashboard — shown right after login.
 * Explains Indian Labour Law complexity + how this AI handles it.
 */

import { useNavigate } from "react-router-dom";
import { useTheme } from "../context/ThemeContext";

const LABOUR_LAW_CHALLENGES = [
  {
    heading: "50+ Acts across multiple codes",
    body: "Indian labour law spans the Industrial Disputes Act 1947, EPF Act 1952, Payment of Wages Act, Factories Act, POSH Act, and four new Labour Codes (2020) — each with different applicability thresholds, notice periods, and penalties.",
  },
  {
    heading: "Old acts vs new codes — both apply",
    body: "The four Labour Codes (Wages, Industrial Relations, Social Security, OSH) have been enacted but are not yet uniformly notified. Employers must track which old act still applies in their state and which new code has superseded it.",
  },
  {
    heading: "State-level variations",
    body: "Many acts give states power to set their own minimum wages, notice periods, and compliance thresholds. An employer in Maharashtra faces different obligations than one in Karnataka under the same central act.",
  },
  {
    heading: "Technical statutory forms",
    body: "Compliance requires filing dozens of official forms — Form A, Form B, Form O3, annual returns, accident registers — each with specific filing deadlines and authority addresses.",
  },
];

const HOW_IT_HELPS = [
  {
    icon: "⊡",
    title: "Precise statutory retrieval",
    body: "Searches 50+ bare acts in a vector database and grades each chunk for relevance before returning it. You get the exact clause — not a summary of the summary.",
  },
  {
    icon: "↔",
    title: "Old act vs new code comparison",
    body: "Compares provisions across the 2020 Labour Codes vs legacy acts, maps section numbers across both systems, and explains savings clauses that preserve past rights during transition.",
  },
  {
    icon: "▤",
    title: "Official form generation",
    body: "Finds the correct statutory form (Form B, Form O3, etc.) from the Central Rules database, fills it from your case details, and generates a downloadable PDF ready for submission.",
  },
  {
    icon: "✓",
    title: "Compliance audit",
    body: "Checks which registers, returns, and notices your establishment must maintain under the Ease of Compliance 2017 framework — with deadlines and penalties for non-compliance.",
  },
  {
    icon: "⚖",
    title: "Anti-hallucination verification",
    body: "Every section number cited in the final response is cross-checked against retrieved evidence. If the AI writes a section that wasn't retrieved from the database, the Reviewer agent rejects it and forces a rewrite.",
  },
];

export default function LandingPage() {
  const navigate        = useNavigate();
  const { theme, toggle } = useTheme();

  return (
    <div style={s.page}>
      {/* Top bar */}
      <div style={s.topBar}>
        <div style={s.brand}>
          <span style={s.brandScale}>⚖</span>
          <div>
            <div style={s.brandName}>LexAssist</div>
            <div style={s.brandSub}>Indian Labour Law AI</div>
          </div>
        </div>
        <div style={s.topActions}>
          <button onClick={toggle} style={s.iconBtn} title="Toggle theme">
            {theme === "dark" ? "☀" : "◑"}
          </button>
          <button
            onClick={() => { localStorage.removeItem("access_token"); window.location.href = "/login"; }}
            style={s.iconBtn} title="Sign out"
          >
            ⎋
          </button>
        </div>
      </div>

      <div style={s.content}>

        {/* Hero */}
        <div style={s.hero}>
          <div style={s.badge}>Multi-Agent RAG · Indian Labour Law</div>
          <h1 style={s.heroTitle}>
            Labour law is complex.<br />
            <span style={s.accent}>LexAssist handles it.</span>
          </h1>
          <p style={s.heroDesc}>
            A multi-agent AI that retrieves statutory clauses, grades them for relevance,
            fills official forms, and verifies every citation before showing you the answer.
          </p>
          <button onClick={() => navigate("/chat")} style={s.ctaBtn}>
            Start a consultation →
          </button>
        </div>

        {/* Why it's hard */}
        <div style={s.sectionGroup}>
          <h2 style={s.sectionHeading}>Why Indian labour law is hard to navigate</h2>
          <div style={s.challengeGrid}>
            {LABOUR_LAW_CHALLENGES.map(c => (
              <div key={c.heading} style={s.challengeCard}>
                <div style={s.challengeHeading}>{c.heading}</div>
                <div style={s.challengeBody}>{c.body}</div>
              </div>
            ))}
          </div>
        </div>

        {/* How the AI handles it */}
        <div style={s.sectionGroup}>
          <h2 style={s.sectionHeading}>How LexAssist handles it</h2>
          <div style={s.helpGrid}>
            {HOW_IT_HELPS.map(h => (
              <div key={h.title} style={s.helpCard}>
                <div style={s.helpIcon}>{h.icon}</div>
                <div style={s.helpTitle}>{h.title}</div>
                <div style={s.helpBody}>{h.body}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Pipeline diagram — text version */}
        <div style={s.sectionGroup}>
          <h2 style={s.sectionHeading}>How a complex query is processed</h2>
          <div style={s.pipeline}>
            {[
              { n: "01", name: "Router",     desc: "Classifies: deep legal task, single fact lookup, or conversation" },
              { n: "02", name: "Planner",    desc: "Decomposes the query into 2–5 research steps, each assigned to a sub-agent" },
              { n: "03", name: "Retriever",  desc: "Searches the relevant act in labor_DB, grades each chunk for relevance (CRAG loop)" },
              { n: "04", name: "Extractor",  desc: "Compresses full section text to the specific operative clause only" },
              { n: "05", name: "Drafter",    desc: "Fills the official Jinja2 HTML form template from your details and generates a PDF" },
              { n: "06", name: "Synthesiser",desc: "Writes the final advice using only retrieved evidence — no training knowledge" },
              { n: "07", name: "Reviewer",   desc: "Checks every section cited. Rejects the response if it finds hallucinated content" },
            ].map((step, i, arr) => (
              <div key={step.n} style={s.pipeRow}>
                <div style={s.pipeLeft}>
                  <span style={s.pipeNum}>{step.n}</span>
                  {i < arr.length - 1 && <div style={s.pipeLine} />}
                </div>
                <div style={s.pipeRight}>
                  <div style={s.pipeName}>{step.name}</div>
                  <div style={s.pipeDesc}>{step.desc}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Disclaimer */}
        <div style={s.disclaimer}>
          Advisory use only. Always verify outputs with a practising advocate before taking legal action.
          LexAssist is not a substitute for qualified legal counsel.
        </div>
      </div>
    </div>
  );
}

const s = {
  page: { height: "100vh", overflowY: "auto", background: "var(--bg-page)", color: "var(--text-primary)", fontFamily: "var(--font-sans)" },
  topBar: {
    display: "flex", alignItems: "center", justifyContent: "space-between",
    padding: "14px 32px", borderBottom: "1px solid var(--border)",
    position: "sticky", top: 0, background: "var(--bg-page)", zIndex: 20,
  },
  brand: { display: "flex", alignItems: "center", gap: 10 },
  brandScale: { fontSize: 20, color: "var(--accent)" },
  brandName: { fontFamily: "var(--font-serif)", fontSize: 16, fontWeight: 700, color: "var(--accent)" },
  brandSub:  { fontSize: 9, color: "var(--text-muted)", letterSpacing: "0.12em", textTransform: "uppercase" },
  topActions: { display: "flex", gap: 8 },
  iconBtn: {
    background: "none", border: "1px solid var(--border)", borderRadius: "var(--radius-sm)",
    color: "var(--text-secondary)", fontSize: 14, width: 32, height: 32,
    cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center",
  },

  content: { maxWidth: 860, margin: "0 auto", padding: "40px 32px 48px" },

  hero: { marginBottom: 56 },
  badge: {
    display: "inline-block", fontSize: 10, letterSpacing: "0.14em", textTransform: "uppercase",
    color: "var(--accent)", background: "var(--accent-light)", border: "1px solid var(--accent-border)",
    borderRadius: 20, padding: "4px 12px", marginBottom: 18,
  },
  heroTitle: {
    fontFamily: "var(--font-serif)", fontSize: 38, fontWeight: 400,
    lineHeight: 1.2, marginBottom: 16, color: "var(--text-primary)",
  },
  accent:    { color: "var(--accent)" },
  heroDesc:  { fontSize: 15, color: "var(--text-secondary)", lineHeight: 1.7, maxWidth: 520, marginBottom: 24 },
  ctaBtn: {
    display: "inline-flex", alignItems: "center", gap: 8,
    background: "var(--accent)", color: "#fff", border: "none",
    borderRadius: "var(--radius-md)", padding: "12px 22px",
    fontSize: 14, fontWeight: 600, cursor: "pointer", fontFamily: "var(--font-sans)",
  },

  sectionGroup: { marginBottom: 48 },
  sectionHeading: {
    fontFamily: "var(--font-serif)", fontSize: 20, fontWeight: 400,
    color: "var(--text-primary)", marginBottom: 20,
  },

  challengeGrid: {
    display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12,
  },
  challengeCard: {
    background: "var(--bg-surface)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-md)", padding: "16px 18px",
  },
  challengeHeading: { fontSize: 13, fontWeight: 600, color: "var(--text-primary)", marginBottom: 6 },
  challengeBody:    { fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.65 },

  helpGrid: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 },
  helpCard: {
    background: "var(--bg-surface)", border: "1px solid var(--border)",
    borderRadius: "var(--radius-md)", padding: "16px 16px",
  },
  helpIcon:  { fontSize: 18, color: "var(--accent)", marginBottom: 8 },
  helpTitle: { fontSize: 13, fontWeight: 600, color: "var(--text-primary)", marginBottom: 5 },
  helpBody:  { fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.65 },

  pipeline: { display: "flex", flexDirection: "column", gap: 0 },
  pipeRow:  { display: "flex", gap: 16, alignItems: "flex-start" },
  pipeLeft: { display: "flex", flexDirection: "column", alignItems: "center", width: 36, flexShrink: 0 },
  pipeNum:  {
    fontSize: 10, fontWeight: 700, color: "var(--accent)",
    fontFamily: "var(--font-mono)", background: "var(--accent-light)",
    border: "1px solid var(--accent-border)", borderRadius: "50%",
    width: 28, height: 28, display: "flex", alignItems: "center", justifyContent: "center",
  },
  pipeLine: { width: 1, flex: 1, background: "var(--border)", minHeight: 20, marginTop: 4 },
  pipeRight: { paddingBottom: 20, flex: 1 },
  pipeName:  { fontSize: 13, fontWeight: 600, color: "var(--text-primary)", marginBottom: 3 },
  pipeDesc:  { fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.6 },

  disclaimer: {
    fontSize: 11, color: "var(--text-faint)", textAlign: "center",
    lineHeight: 1.6, padding: "0 20px",
  },
};