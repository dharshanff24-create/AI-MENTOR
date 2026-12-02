import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, SendHorizonal, Sparkles } from "lucide-react";
import { api } from "./api/client";
import Header from "./components/Header";
import MessageBubble from "./components/MessageBubble";
import Sidebar from "./components/Sidebar";
import TypingIndicator from "./components/TypingIndicator";
import WelcomeView from "./components/WelcomeView";
import AnalyticsDashboard from "./pages/AnalyticsDashboard";
import TopicsExplorer from "./pages/TopicsExplorer";

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("alcott_theme") || "dark");
  const [language, setLanguage] = useState(() => localStorage.getItem("alcott_lang") || "en");
  const [activeView, setActiveView] = useState("chat");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [backendOnline, setBackendOnline] = useState(true);
  const [kbCount, setKbCount] = useState(84);
  const [topics, setTopics] = useState([]);
  const [suggestedQuestions, setSuggestedQuestions] = useState([]);

  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);

  const [inputText, setInputText] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [errorBanner, setErrorBanner] = useState("");

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("alcott_theme", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("alcott_lang", language);
  }, [language]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  const loadInitialData = async () => {
    try {
      const [health, topicsRes, historyRes] = await Promise.all([
        api.getHealth(),
        api.getTopics(),
        api.getHistory(),
      ]);
      setBackendOnline(true);
      setKbCount(health?.knowledge_base?.total_faqs || 84);
      setTopics(topicsRes?.topics || []);
      setSuggestedQuestions(topicsRes?.suggested_questions || []);
      setSessions(historyRes?.sessions || []);
      if (historyRes?.session) {
        setActiveSessionId(historyRes.session.session_id);
        setMessages(historyRes.session.messages || []);
      }
      setErrorBanner("");
    } catch (err) {
      setBackendOnline(false);
      setErrorBanner(err.message || "Unable to connect to Python Flask backend.");
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  const refreshSessionsList = async (selectedId = activeSessionId) => {
    try {
      const historyRes = await api.getHistory(selectedId || undefined);
      setSessions(historyRes?.sessions || []);
    } catch {
      // Non-blocking refresh failure.
    }
  };

  const handleSelectSession = async (sessionId) => {
    setSidebarOpen(false);
    setActiveView("chat");
    setErrorBanner("");
    try {
      const res = await api.getHistory(sessionId);
      setActiveSessionId(sessionId);
      setMessages(res?.session?.messages || []);
      setSessions(res?.sessions || []);
    } catch (err) {
      setErrorBanner(err.message || "Failed to load conversation.");
    }
  };

  const handleNewChat = async () => {
    setSidebarOpen(false);
    setActiveView("chat");
    setErrorBanner("");
    try {
      const res = await api.createConversation(language);
      const newSession = res.session;
      setActiveSessionId(newSession.session_id);
      setMessages([]);
      await refreshSessionsList(newSession.session_id);
    } catch {
      // Allow starting locally and let /api/chat create the session on send.
      setActiveSessionId(null);
      setMessages([]);
    }
  };

  const handleDeleteSession = async (sessionId) => {
    try {
      await api.deleteHistory({ sessionId });
      const remaining = sessions.filter((s) => s.session_id !== sessionId);
      setSessions(remaining);
      if (activeSessionId === sessionId) {
        if (remaining.length > 0) {
          await handleSelectSession(remaining[0].session_id);
        } else {
          setActiveSessionId(null);
          setMessages([]);
        }
      }
    } catch (err) {
      setErrorBanner(err.message || "Could not delete conversation.");
    }
  };

  const handleClearCurrentChat = async () => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }
    await handleDeleteSession(activeSessionId);
  };

  const handleClearAll = async () => {
    try {
      await api.deleteHistory({ all: true });
      setSessions([]);
      setActiveSessionId(null);
      setMessages([]);
    } catch (err) {
      setErrorBanner(err.message || "Failed to clear conversation history.");
    }
  };

  const sendMessageText = async (rawText) => {
    const trimmed = (rawText || "").trim();
    if (!trimmed) {
      setErrorBanner("Please type a question before sending.");
      return;
    }
    if (isSending) return;

    setErrorBanner("");
    setActiveView("chat");
    const tempUserId = `temp-user-${Date.now()}`;
    const optimisticUserMsg = {
      id: tempUserId,
      role: "user",
      content: trimmed,
      timestamp: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, optimisticUserMsg]);
    setInputText("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    setIsSending(true);

    try {
      const response = await api.sendMessage({
        message: trimmed,
        sessionId: activeSessionId,
        language,
      });

      setBackendOnline(true);
      setActiveSessionId(response.session_id);

      const assistantMsg = {
        id: response.message_id || `ast-${Date.now()}`,
        role: "assistant",
        content: response.reply,
        timestamp: response.timestamp || new Date().toISOString(),
        meta: {
          topic: response.topic,
          confidence: response.confidence,
          intent: response.intent,
          sentiment: response.sentiment,
          language: response.language,
          matched_question: response.matched_question,
          example: response.example,
          is_fallback: response.is_fallback,
          is_followup: response.is_followup,
          suggestions: response.suggestions || [],
        },
      };

      setMessages((prev) => [...prev, assistantMsg]);
      await refreshSessionsList(response.session_id);
    } catch (err) {
      setBackendOnline(false);
      setErrorBanner(err.message || "Failed to reach the AI backend.");
      // Remove optimistic message only if we want user to retry cleanly, or keep input intact:
      setMessages((prev) => prev.filter((m) => m.id !== tempUserId));
      setInputText(trimmed);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessageText(inputText);
    }
  };

  const handleTextareaChange = (e) => {
    setInputText(e.target.value);
    if (errorBanner) setErrorBanner("");
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 150)}px`;
  };

  const latestAssistantIndex = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "assistant") return i;
    }
    return -1;
  })();

  return (
    <div className="app-shell">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewChat}
        onDeleteSession={handleDeleteSession}
        onClearAll={handleClearAll}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="main-workspace">
        <Header
          activeView={activeView}
          onChangeView={setActiveView}
          theme={theme}
          onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          language={language}
          onChangeLanguage={setLanguage}
          backendOnline={backendOnline}
          kbCount={kbCount}
          onClearCurrentChat={handleClearCurrentChat}
          onOpenSidebar={() => setSidebarOpen(true)}
          hasMessages={messages.length > 0}
        />

        {errorBanner && (
          <div className="global-error-bar" role="alert">
            <AlertCircle size={16} />
            <span>{errorBanner}</span>
            {!backendOnline && (
              <button className="retry-link" onClick={loadInitialData}>
                Reconnect
              </button>
            )}
          </div>
        )}

        {activeView === "analytics" ? (
          <AnalyticsDashboard />
        ) : activeView === "topics" ? (
          <TopicsExplorer topics={topics} onAskQuestion={(q) => sendMessageText(q)} />
        ) : (
          <main className="chat-container">
            <div className="messages-scroll">
              {messages.length === 0 ? (
                <WelcomeView
                  suggestedQuestions={suggestedQuestions}
                  onSelectPrompt={(q) => sendMessageText(q)}
                />
              ) : (
                <div className="messages-list">
                  {messages.map((msg, idx) => (
                    <MessageBubble
                      key={msg.id || idx}
                      message={msg}
                      isLatestAssistant={idx === latestAssistantIndex && !isSending}
                      onQuickFollowup={(q) => sendMessageText(q)}
                      onAskSuggestion={(q) => sendMessageText(q)}
                    />
                  ))}
                  {isSending && <TypingIndicator />}
                  <div ref={messagesEndRef} />
                </div>
              )}
            </div>

            <div className="composer-dock">
              <form
                className="composer-box"
                onSubmit={(e) => {
                  e.preventDefault();
                  sendMessageText(inputText);
                }}
              >
                <Sparkles size={17} className="composer-sparkle" />
                <textarea
                  ref={textareaRef}
                  rows={1}
                  value={inputText}
                  onChange={handleTextareaChange}
                  onKeyDown={handleKeyDown}
                  placeholder={
                    language === "ta"
                      ? "உங்கள் சந்தேகத்தை இங்கே கேளுங்கள்... (Enter அனுப்ப)"
                      : language === "hi"
                        ? "यहाँ अपना प्रश्न पूछें... (भेजने के लिए Enter दबाएँ)"
                        : "Ask a Python, ML, Deep Learning, NLP, Data Science, or Internship doubt..."
                  }
                  disabled={isSending}
                  aria-label="Message input"
                />
                <button
                  type="submit"
                  className="send-btn"
                  disabled={isSending || !inputText.trim()}
                  title="Send message (Enter)"
                  aria-label="Send message"
                >
                  <SendHorizonal size={18} />
                </button>
              </form>
              <div className="composer-hint">
                Press <kbd>Enter</kbd> to send · <kbd>Shift + Enter</kbd> for new line · Real-time
                NLTK + Scikit-learn TF-IDF backend
              </div>
            </div>
          </main>
        )}
      </div>
    </div>
  );
}
