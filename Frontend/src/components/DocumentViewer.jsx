/**
 * components/DocumentViewer.jsx
 * ==============================
 * Right-side panel that renders the drafted legal notice.
 * Shows an embedded PDF iframe once the Drafter agent finishes,
 * or an HTML preview of the Jinja2-rendered notice before PDF generation.
 *
 * Props:
 *   pdfPath    : string | null   — absolute URL or path to the generated PDF
 *   draftHtml  : string | null   — raw HTML from the Jinja2 template (preview)
 *   isLoading  : boolean
 */

export default function DocumentViewer({ pdfPath, draftHtml, isLoading }) {
  const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
  const pdfUrl = pdfPath ? `${BASE_URL}/files/${pdfPath}` : null;

  return (
    <div style={styles.container}>
      {/* Header */}
      <div style={styles.header}>
        <span style={styles.headerIcon}>📄</span>
        <span style={styles.headerTitle}>Legal Notice Draft</span>
        {pdfUrl && (
          <a
            href={pdfUrl}
            download="legal_notice.pdf"
            style={styles.downloadBtn}
          >
            ↓ Download PDF
          </a>
        )}
      </div>

      {/* Content area */}
      <div style={styles.content}>
        {isLoading && !pdfUrl && !draftHtml && (
          <LoadingState />
        )}

        {pdfUrl ? (
          <iframe
            src={`${pdfUrl}#toolbar=0`}
            style={styles.iframe}
            title="Legal Notice PDF"
          />
        ) : draftHtml ? (
          <div
            style={styles.htmlPreview}
            dangerouslySetInnerHTML={{ __html: draftHtml }}
          />
        ) : !isLoading ? (
          <EmptyState />
        ) : null}
      </div>
    </div>
  );
}

// ── Sub-components ────────────────────────────────────────────────────────

function EmptyState() {
  return (
    <div style={styles.empty}>
      <div style={styles.emptyIcon}>📜</div>
      <p style={styles.emptyTitle}>No document yet</p>
      <p style={styles.emptyDesc}>
        Ask about termination, PF, gratuity, or wages to generate a
        formal legal notice
      </p>
      <div style={styles.examplesList}>
        {[
          "Draft a notice for unpaid PF",
          "My employer didn't give 30 days notice",
          "Demand gratuity after 5 years service",
        ].map((ex) => (
          <span key={ex} style={styles.exampleChip}>
            {ex}
          </span>
        ))}
      </div>
    </div>
  );
}

function LoadingState() {
  return (
    <div style={styles.empty}>
      <div style={styles.spinner} />
      <p style={styles.emptyDesc}>Agents are drafting your legal notice…</p>
    </div>
  );
}

// ===========================================================================
// Styles
// ===========================================================================

const styles = {
  container: {
    height: "100%",
    display: "flex",
    flexDirection: "column",
    background: "#0A0A0A",
    borderLeft: "1px solid #1A1A1A",
  },

  header: {
    display: "flex",
    alignItems: "center",
    gap: 8,
    padding: "14px 18px",
    borderBottom: "1px solid #1E1E1E",
    background: "#0D0D0D",
    position: "sticky",
    top: 0,
    zIndex: 10,
  },
  headerIcon: { fontSize: 14 },
  headerTitle: {
    flex: 1,
    fontSize: 11,
    letterSpacing: "0.12em",
    color: "#666",
    textTransform: "uppercase",
    fontFamily: "'IBM Plex Mono', monospace",
  },
  downloadBtn: {
    fontSize: 10,
    color: "#D4A853",
    background: "rgba(212,168,83,0.08)",
    border: "1px solid rgba(212,168,83,0.2)",
    borderRadius: 6,
    padding: "4px 10px",
    textDecoration: "none",
    letterSpacing: "0.05em",
    fontFamily: "'IBM Plex Mono', monospace",
    transition: "all 0.2s ease",
  },

  content: {
    flex: 1,
    overflow: "hidden",
    position: "relative",
  },

  iframe: {
    width: "100%",
    height: "100%",
    border: "none",
    background: "#fff",
  },

  htmlPreview: {
    height: "100%",
    overflowY: "auto",
    padding: 24,
    background: "#FAFAF8",
    color: "#111",
    fontFamily: "'Crimson Pro', 'Georgia', serif",
    fontSize: 13,
    lineHeight: 1.8,
  },

  empty: {
    height: "100%",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    gap: 14,
    padding: 32,
    opacity: 0.5,
  },
  emptyIcon: {
    fontSize: 40,
    filter: "grayscale(0.5)",
  },
  emptyTitle: {
    fontSize: 14,
    color: "#666",
    margin: 0,
    fontFamily: "'Crimson Pro', Georgia, serif",
    letterSpacing: "0.03em",
  },
  emptyDesc: {
    fontSize: 11,
    color: "#444",
    textAlign: "center",
    lineHeight: 1.7,
    maxWidth: 220,
    margin: 0,
    fontFamily: "'IBM Plex Mono', monospace",
  },
  examplesList: {
    display: "flex",
    flexDirection: "column",
    gap: 6,
    alignItems: "center",
  },
  exampleChip: {
    fontSize: 10,
    color: "#555",
    background: "#111",
    border: "1px solid #1E1E1E",
    borderRadius: 20,
    padding: "4px 12px",
    fontFamily: "'IBM Plex Mono', monospace",
  },

  spinner: {
    width: 28,
    height: 28,
    border: "2px solid #1E1E1E",
    borderTop: "2px solid #D4A853",
    borderRadius: "50%",
    animation: "spin 0.8s linear infinite",
  },
};