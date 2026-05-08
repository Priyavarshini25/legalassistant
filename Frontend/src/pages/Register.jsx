/**
 * pages/Register.jsx
 * ==================
 * Create account page.
 * Calls register() from apiClient.js — token is stored inside register().
 * On success navigates directly to Dashboard (/).
 */

import { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import { register } from "../services/apiClient";

export default function Register() {
  const navigate = useNavigate();
  const [fullName, setFullName]             = useState("");
  const [email, setEmail]                   = useState("");
  const [password, setPassword]             = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [loading, setLoading]               = useState(false);
  const [error, setError]                   = useState(null);
  const [focused, setFocused]               = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);

    if (!fullName.trim())          { setError("Full name is required."); return; }
    if (!email)                    { setError("Email is required."); return; }
    if (password.length < 8)       { setError("Password must be at least 8 characters."); return; }
    if (password !== confirmPassword) { setError("Passwords do not match."); return; }

    setLoading(true);
    try {
      // register() now stores the JWT itself — no second login() call needed
      await register(email, password, fullName.trim());
      navigate("/", { replace: true });
    } catch (err) {
      // Show the exact message from the backend (409 conflict, 422 validation, 500, etc.)
      const detail = err?.response?.data?.detail;
      if (typeof detail === "string") {
        setError(detail);
      } else if (Array.isArray(detail)) {
        // Pydantic validation errors come as an array of objects
        setError(detail.map((e) => e.msg).join(" • "));
      } else if (err?.message === "Network Error") {
        setError("Cannot reach the server. Make sure the backend is running on port 8000.");
      } else {
        setError(`Error ${err?.response?.status || "unknown"}: ${err?.message || "Registration failed."}`);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={s.page}>
      <div style={s.gridOverlay} />
      <ScalesWatermark />

      <div style={s.card}>
        <Brand />
        <div style={s.divider} />

        <h1 style={s.title}>Create your account</h1>

        {error && <ErrorBanner message={error} />}

        <form onSubmit={handleSubmit} style={s.form} noValidate>
          <Field
            id="fullName" label="Full Name" type="text"
            value={fullName} onChange={setFullName}
            placeholder="e.g. Arun Kumar"
            focused={focused === "fullName"}
            onFocus={() => setFocused("fullName")}
            onBlur={() => setFocused(null)}
            disabled={loading} autoComplete="name"
          />
          <Field
            id="email" label="Email Address" type="email"
            value={email} onChange={setEmail}
            placeholder="you@example.com"
            focused={focused === "email"}
            onFocus={() => setFocused("email")}
            onBlur={() => setFocused(null)}
            disabled={loading} autoComplete="email"
          />
          <Field
            id="password" label="Password" type="password"
            value={password} onChange={setPassword}
            placeholder="Min. 8 characters"
            focused={focused === "password"}
            onFocus={() => setFocused("password")}
            onBlur={() => setFocused(null)}
            disabled={loading} autoComplete="new-password"
          />

          {/* Password strength indicator */}
          {password.length > 0 && (
            <PasswordStrength password={password} />
          )}

          <Field
            id="confirmPassword" label="Confirm Password" type="password"
            value={confirmPassword} onChange={setConfirmPassword}
            placeholder="Re-enter password"
            focused={focused === "confirmPassword"}
            onFocus={() => setFocused("confirmPassword")}
            onBlur={() => setFocused(null)}
            disabled={loading} autoComplete="new-password"
          />

          <SubmitButton loading={loading} label="Create Account" loadingLabel="Creating account…" />
        </form>

        <p style={s.switchText}>
          Already have an account?{" "}
          <Link to="/login" style={s.switchLink}>Sign in</Link>
        </p>
        <p style={s.disclaimer}>
          Advisory use only. Not a substitute for qualified legal counsel.
        </p>
      </div>
    </div>
  );
}

// ── Password strength bar ──────────────────────────────────────────────────

function PasswordStrength({ password }) {
  const score = getStrength(password);
  const labels = ["Too short", "Weak", "Fair", "Strong", "Very strong"];
  const colors = ["#E74C3C", "#E8943A", "#D4A853", "#2ECC71", "#27AE60"];
  return (
    <div style={{ marginTop: -8 }}>
      <div style={{ display: "flex", gap: 3, marginBottom: 4 }}>
        {[0, 1, 2, 3].map((i) => (
          <div
            key={i}
            style={{
              flex: 1, height: 3, borderRadius: 2,
              background: i < score ? colors[score - 1] : "#1E1E1E",
              transition: "background 0.3s",
            }}
          />
        ))}
      </div>
      <p style={{ fontSize: 9, color: colors[score - 1] || "#444", margin: 0, letterSpacing: "0.1em" }}>
        {labels[score - 1] || ""}
      </p>
    </div>
  );
}

function getStrength(pw) {
  let score = 0;
  if (pw.length >= 8)  score++;
  if (pw.length >= 12) score++;
  if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score++;
  if (/[0-9]/.test(pw)) score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  return Math.min(score, 4);
}

// ── Shared sub-components ──────────────────────────────────────────────────

function Brand() {
  return (
    <div style={s.brand}>
      <span style={s.brandIcon}>⚖</span>
      <div>
        <p style={s.brandName}>LexAssist</p>
        <p style={s.brandSub}>Indian Labour Law AI</p>
      </div>
    </div>
  );
}

function ErrorBanner({ message }) {
  return (
    <div style={s.errorBanner}>
      <span style={s.errorDot}>!</span>
      <span style={s.errorText}>{message}</span>
    </div>
  );
}

function Field({ id, label, type, value, onChange, placeholder, focused, onFocus, onBlur, disabled, autoComplete }) {
  return (
    <div style={s.fieldGroup}>
      <label style={s.label} htmlFor={id}>{label}</label>
      <input
        id={id} type={type} value={value} placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
        onFocus={onFocus} onBlur={onBlur}
        disabled={disabled} autoComplete={autoComplete}
        style={s.input(focused)}
      />
    </div>
  );
}

function SubmitButton({ loading, label, loadingLabel }) {
  return (
    <button type="submit" disabled={loading} style={s.submitBtn(loading)}>
      {loading ? (
        <span style={s.btnInner}><span style={s.spinner} />{loadingLabel}</span>
      ) : (
        <span style={s.btnInner}>{label}<span>→</span></span>
      )}
    </button>
  );
}

function ScalesWatermark() {
  return (
    <svg viewBox="0 0 200 200" style={s.watermark} aria-hidden="true">
      <line x1="100" y1="50" x2="100" y2="160" stroke="#D4A853" strokeWidth="1.5" opacity="0.1" />
      <line x1="40"  y1="70" x2="160" y2="70"  stroke="#D4A853" strokeWidth="1.5" opacity="0.1" />
      <polygon points="100,42 106,58 94,58" fill="#D4A853" opacity="0.08" />
      <line x1="50"  y1="70" x2="50"  y2="100" stroke="#D4A853" strokeWidth="1" opacity="0.1" />
      <line x1="150" y1="70" x2="150" y2="100" stroke="#D4A853" strokeWidth="1" opacity="0.1" />
      <ellipse cx="50"  cy="103" rx="22" ry="6" fill="none" stroke="#D4A853" strokeWidth="1" opacity="0.1" />
      <ellipse cx="150" cy="103" rx="22" ry="6" fill="none" stroke="#D4A853" strokeWidth="1" opacity="0.1" />
      <line x1="80" y1="160" x2="120" y2="160" stroke="#D4A853" strokeWidth="2" opacity="0.1" />
    </svg>
  );
}

// ── Styles ─────────────────────────────────────────────────────────────────

const s = {
  page: {
    minHeight: "100vh", background: "#0A0A0A",
    display: "flex", alignItems: "center", justifyContent: "center",
    padding: "24px 16px", position: "relative", overflow: "hidden",
    fontFamily: "'IBM Plex Mono', 'Fira Code', monospace",
  },
  gridOverlay: {
    position: "absolute", inset: 0,
    backgroundImage: "linear-gradient(#1A1A1A 1px, transparent 1px), linear-gradient(90deg, #1A1A1A 1px, transparent 1px)",
    backgroundSize: "48px 48px", opacity: 0.3, pointerEvents: "none",
  },
  watermark: {
    position: "absolute", width: 500, height: 500,
    top: "50%", left: "50%", transform: "translate(-50%, -50%)",
    pointerEvents: "none",
  },
  card: {
    position: "relative", zIndex: 1,
    width: "100%", maxWidth: 400,
    background: "#0D0D0D", border: "1px solid #1E1E1E", borderRadius: 12,
    padding: "36px 32px 28px",
    boxShadow: "0 0 0 1px #111, 0 24px 64px rgba(0,0,0,0.6)",
    animation: "fadeSlideIn 0.35s ease",
  },
  brand: { display: "flex", alignItems: "center", gap: 14, marginBottom: 20 },
  brandIcon: { fontSize: 28, lineHeight: 1 },
  brandName: {
    margin: 0, fontSize: 16, fontWeight: 700, color: "#D4A853",
    letterSpacing: "0.06em", fontFamily: "'Crimson Pro', 'Georgia', serif",
  },
  brandSub: {
    margin: 0, fontSize: 9, color: "#444",
    letterSpacing: "0.14em", textTransform: "uppercase", marginTop: 2,
  },
  divider: {
    height: 1,
    background: "linear-gradient(90deg, transparent, #2A2A2A 30%, #2A2A2A 70%, transparent)",
    marginBottom: 24,
  },
  title: {
    margin: "0 0 20px", fontSize: 17, fontWeight: 400, color: "#C8C8C8",
    fontFamily: "'Crimson Pro', 'Georgia', serif", letterSpacing: "0.02em",
  },
  errorBanner: {
    display: "flex", alignItems: "flex-start", gap: 10,
    background: "rgba(231,76,60,0.08)", border: "1px solid rgba(231,76,60,0.25)",
    borderRadius: 6, padding: "10px 12px", marginBottom: 16,
    animation: "fadeSlideIn 0.2s ease",
  },
  errorDot: {
    flexShrink: 0, width: 16, height: 16, borderRadius: "50%",
    background: "rgba(231,76,60,0.25)", border: "1px solid rgba(231,76,60,0.5)",
    fontSize: 10, color: "#E74C3C", fontWeight: 700,
    display: "inline-flex", alignItems: "center", justifyContent: "center",
  },
  errorText: { fontSize: 11, color: "#E88080", lineHeight: 1.5 },
  form: { display: "flex", flexDirection: "column", gap: 16, marginBottom: 20 },
  fieldGroup: { display: "flex", flexDirection: "column", gap: 6 },
  label: { fontSize: 9, letterSpacing: "0.14em", textTransform: "uppercase", color: "#555" },
  input: (focused) => ({
    width: "100%", boxSizing: "border-box",
    background: focused ? "#111" : "#0A0A0A",
    border: `1px solid ${focused ? "#D4A85366" : "#1E1E1E"}`,
    borderRadius: 6, padding: "11px 14px", fontSize: 13, color: "#D0D0D0",
    fontFamily: "'IBM Plex Mono', monospace", outline: "none",
    transition: "border-color 0.2s, background 0.2s",
    boxShadow: focused ? "0 0 0 3px rgba(212,168,83,0.06)" : "none",
  }),
  submitBtn: (loading) => ({
    marginTop: 4, width: "100%", padding: "13px 20px",
    background: loading ? "rgba(212,168,83,0.06)" : "linear-gradient(135deg, #2C1E06, #3D2A0A)",
    border: `1px solid ${loading ? "rgba(212,168,83,0.12)" : "rgba(212,168,83,0.35)"}`,
    borderRadius: 8, cursor: loading ? "not-allowed" : "pointer",
    color: loading ? "#7A6030" : "#D4A853",
    fontSize: 12, fontFamily: "'IBM Plex Mono', monospace",
    letterSpacing: "0.1em", fontWeight: 600, transition: "all 0.2s",
  }),
  btnInner: { display: "flex", alignItems: "center", justifyContent: "center", gap: 8 },
  spinner: {
    width: 12, height: 12,
    border: "1.5px solid rgba(212,168,83,0.2)", borderTop: "1.5px solid #D4A853",
    borderRadius: "50%", animation: "spin 0.7s linear infinite",
  },
  switchText: { textAlign: "center", fontSize: 11, color: "#444", margin: "0 0 14px" },
  switchLink: {
    color: "#D4A853", fontSize: 11, fontFamily: "'IBM Plex Mono', monospace",
    textDecoration: "underline", textDecorationColor: "rgba(212,168,83,0.3)",
    textUnderlineOffset: 3,
  },
  disclaimer: { textAlign: "center", fontSize: 9, color: "#2A2A2A", margin: 0, letterSpacing: "0.08em" },
};