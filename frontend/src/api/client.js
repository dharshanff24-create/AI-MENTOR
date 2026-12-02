const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

async function requestJson(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      signal: controller.signal,
      ...options,
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || `Request failed with status ${response.status}`);
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Backend request timed out. Please verify the Flask server is running.");
    }
    if (err.message === "Failed to fetch" || err.name === "TypeError") {
      throw new Error("Cannot reach the Python Flask backend. Ensure it is running on port 5000.");
    }
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}

export const api = {
  getHealth: () => requestJson("/health"),
  getTopics: () => requestJson("/topics"),
  createConversation: (language = "en") =>
    requestJson("/conversations", {
      method: "POST",
      body: JSON.stringify({ language }),
    }),
  sendMessage: ({ message, sessionId, language }) =>
    requestJson("/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        session_id: sessionId || undefined,
        language,
      }),
    }),
  getHistory: (sessionId) =>
    requestJson(sessionId ? `/history?session_id=${encodeURIComponent(sessionId)}` : "/history"),
  deleteHistory: ({ sessionId, all = false } = {}) => {
    const query = all
      ? "?all=true"
      : sessionId
        ? `?session_id=${encodeURIComponent(sessionId)}`
        : "?all=true";
    return requestJson(`/history${query}`, { method: "DELETE" });
  },
  getAnalytics: () => requestJson("/analytics"),
};
