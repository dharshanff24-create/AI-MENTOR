import React from "react";
import {
  BarChart3,
  BookOpen,
  Bot,
  Eraser,
  Globe,
  Menu,
  MessageSquareText,
  Moon,
  Sun,
} from "lucide-react";

const LANGUAGES = [
  { code: "en", label: "English" },
  { code: "ta", label: "தமிழ்" },
  { code: "hi", label: "हिन्दी" },
];

export default function Header({
  activeView,
  onChangeView,
  theme,
  onToggleTheme,
  language,
  onChangeLanguage,
  backendOnline,
  kbCount,
  onClearCurrentChat,
  onOpenSidebar,
  hasMessages,
}) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          className="icon-btn mobile-only"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
        >
          <Menu size={20} />
        </button>

        <div className="assistant-profile">
          <div className="assistant-avatar-ring">
            <Bot size={18} />
            <span className={`status-dot ${backendOnline ? "online" : "offline"}`} />
          </div>
          <div>
            <div className="assistant-name">Alcott AI Mentor</div>
            <div className="assistant-status">
              {backendOnline
                ? `Online · TF-IDF + Cosine NLP (${kbCount || 84} FAQs)`
                : "Offline · Check Flask Backend"}
            </div>
          </div>
        </div>
      </div>

      <nav className="view-tabs" aria-label="Workspace views">
        <button
          className={`view-tab ${activeView === "chat" ? "active" : ""}`}
          onClick={() => onChangeView("chat")}
        >
          <MessageSquareText size={15} />
          <span>Chat</span>
        </button>
        <button
          className={`view-tab ${activeView === "topics" ? "active" : ""}`}
          onClick={() => onChangeView("topics")}
        >
          <BookOpen size={15} />
          <span>Knowledge Base</span>
        </button>
        <button
          className={`view-tab ${activeView === "analytics" ? "active" : ""}`}
          onClick={() => onChangeView("analytics")}
        >
          <BarChart3 size={15} />
          <span>Analytics</span>
        </button>
      </nav>

      <div className="topbar-actions">
        <div className="lang-select-wrap" title="Assistant response language">
          <Globe size={14} />
          <select
            value={language}
            onChange={(e) => onChangeLanguage(e.target.value)}
            aria-label="Select language"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label}
              </option>
            ))}
          </select>
        </div>

        {activeView === "chat" && hasMessages && (
          <button
            className="action-pill-btn"
            onClick={onClearCurrentChat}
            title="Clear current conversation"
          >
            <Eraser size={15} />
            <span className="hide-sm">Clear Chat</span>
          </button>
        )}

        <button
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme"}
          aria-label="Toggle color theme"
        >
          {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
        </button>
      </div>
    </header>
  );
}
