import React, { useMemo, useState } from "react";
import {
  Bot,
  MessageSquare,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";

export default function Sidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onClearAll,
  isOpen,
  onClose,
}) {
  const [searchTerm, setSearchTerm] = useState("");

  const filteredSessions = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        (s.title || "").toLowerCase().includes(q) ||
        (s.last_topic || "").toLowerCase().includes(q)
    );
  }, [sessions, searchTerm]);

  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`sidebar ${isOpen ? "open" : ""}`} aria-label="Conversation history">
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <Bot size={20} />
            </div>
            <div>
              <div className="brand-title">Alcott AI</div>
              <div className="brand-subtitle">Doubt Assistant</div>
            </div>
          </div>
          <button className="icon-btn mobile-only" onClick={onClose} title="Close sidebar">
            <X size={18} />
          </button>
        </div>

        <button className="new-chat-btn" onClick={onNewChat}>
          <Plus size={17} />
          <span>New Doubt Session</span>
        </button>

        <div className="sidebar-search">
          <Search size={14} className="search-icon" />
          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Search conversations..."
            aria-label="Search conversations"
          />
        </div>

        <div className="sidebar-section-label">
          <span>Recent Sessions ({filteredSessions.length})</span>
          {sessions.length > 0 && (
            <button
              className="text-danger-btn"
              onClick={onClearAll}
              title="Clear all saved conversations"
            >
              Clear All
            </button>
          )}
        </div>

        <div className="session-list">
          {filteredSessions.length === 0 ? (
            <div className="empty-sessions">
              <Sparkles size={18} />
              <p>{searchTerm ? "No matching chats" : "Start asking a doubt to save history"}</p>
            </div>
          ) : (
            filteredSessions.map((session) => {
              const active = session.session_id === activeSessionId;
              return (
                <div
                  key={session.session_id}
                  className={`session-item ${active ? "active" : ""}`}
                  onClick={() => onSelectSession(session.session_id)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      onSelectSession(session.session_id);
                    }
                  }}
                >
                  <MessageSquare size={15} className="session-icon" />
                  <div className="session-meta">
                    <div className="session-title">{session.title || "New Doubt Session"}</div>
                    <div className="session-sub">
                      {session.last_topic || "General"} · {session.message_count || 0} msgs
                    </div>
                  </div>
                  <button
                    className="session-delete-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteSession(session.session_id);
                    }}
                    title="Delete session"
                    aria-label={`Delete ${session.title}`}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              );
            })
          )}
        </div>

        <div className="sidebar-footer">
          <div className="intern-card">
            <div className="intern-badge">Data Alcott Systems</div>
            <div className="intern-name">Dharshan M</div>
            <div className="intern-meta">ID: DAS015035 · Task: AI-LT-006</div>
          </div>
        </div>
      </aside>
    </>
  );
}
