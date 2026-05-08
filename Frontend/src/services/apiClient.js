/**
 * services/apiClient.js
 * =====================
 * Centralised API client.
 * Updated: streamChat now handles plan_shown event (all steps before execution).
 */

import axios from "axios";

const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const api = axios.create({
  baseURL: BASE_URL,
  timeout: 30_000,
  headers: { "Content-Type": "application/json" },
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem("access_token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      const path = window.location.pathname;
      if (path !== "/login" && path !== "/register") {
        localStorage.removeItem("access_token");
        window.location.href = "/login";
      }
    }
    return Promise.reject(err);
  }
);

export const login = async (email, password) => {
  const { data } = await api.post("/api/auth/login", { email, password });
  localStorage.setItem("access_token", data.access_token);
  return data;
};

export const register = async (email, password, full_name) => {
  const { data } = await api.post("/api/auth/register", { email, password, full_name });
  localStorage.setItem("access_token", data.access_token);
  return data;
};

export const logout = () => {
  localStorage.removeItem("access_token");
  window.location.href = "/login";
};

/**
 * streamChat — SSE streaming with all event types.
 *
 * Handlers:
 *   onPlanShown    ({ plan_steps })          — ALL steps shown before execution
 *   onPlanUpdate   ({ plan_steps })          — step status changed
 *   onAgentThought ({ agent, content, role}) — thinking / agent_thought
 *   onFinalResponse({ content, pdf_path })
 *   onError        ({ message })
 *   onDone         ()
 */
export const streamChat = async ({
  sessionId, message, entityOverrides = {},
  onAgentThought, onPlanShown, onPlanUpdate,
  onFinalResponse, onError, onDone, signal,
}) => {
  const token = localStorage.getItem("access_token");

  const response = await fetch(`${BASE_URL}/api/chat/message`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      session_id:       sessionId,
      message,
      entity_overrides: entityOverrides,
    }),
    signal,
  });

  if (!response.ok) {
    const text = await response.text();
    onError?.({ message: `Server error ${response.status}: ${text}` });
    return;
  }

  const reader  = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop();

    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;

      let event;
      try { event = JSON.parse(jsonStr); }
      catch { continue; }

      switch (event.type) {
        case "thinking":
        case "agent_thought":
          onAgentThought?.({ agent: event.agent, content: event.content, role: event.type });
          break;
        case "plan_shown":
          onPlanShown?.({ plan_steps: event.plan_steps });
          break;
        case "plan_update":
          onPlanUpdate?.({ plan_steps: event.plan_steps });
          break;
        case "final_response":
          onFinalResponse?.({ content: event.content, pdf_path: event.pdf_path });
          break;
        case "error":
          onError?.({ message: event.message });
          break;
        case "done":
          onDone?.();
          break;
      }
    }
  }
};

export default api;