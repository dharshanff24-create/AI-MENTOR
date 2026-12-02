import React, { useState } from "react";
import {
  AlertCircle,
  Bot,
  Check,
  Code2,
  Copy,
  CornerDownRight,
  Gauge,
  HelpCircle,
  Lightbulb,
  RefreshCw,
  Smile,
  Sparkles,
  Tag,
  User,
} from "lucide-react";

function renderFormattedText(text) {
  if (!text) return null;
  const paragraphs = text.split("\n");
  return paragraphs.map((line, idx) => {
    // Parse simple **bold**, *italic*, and `code` tokens cleanly without HTML injection.
    const segments = [];
    const regex = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;

    while ((match = regex.exec(line)) !== null) {
      if (match.index > lastIndex) {
        segments.push(line.slice(lastIndex, match.index));
      }
      const token = match[0];
      if (token.startsWith("**")) {
        segments.push(<strong key={`${idx}-${match.index}`}>{token.slice(2, -2)}</strong>);
      } else if (token.startsWith("*")) {
        segments.push(<em key={`${idx}-${match.index}`}>{token.slice(1, -1)}</em>);
      } else if (token.startsWith("`")) {
        segments.push(
          <code key={`${idx}-${match.index}`} className="inline-code">
            {token.slice(1, -1)}
          </code>
        );
      }
      lastIndex = regex.lastIndex;
    }
    if (lastIndex < line.length) {
      segments.push(line.slice(lastIndex));
    }

    if (!line.trim()) {
      return <div key={idx} className="para-gap" />;
    }
    return (
      <p key={idx} className="msg-paragraph">
        {segments}
      </p>
    );
  });
}

function formatTime(iso) {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

export default function MessageBubble({ message, onQuickFollowup, onAskSuggestion, isLatestAssistant }) {
  const [copiedAnswer, setCopiedAnswer] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);

  const isUser = message.role === "user";
  const meta = message.meta || {};
  const confidencePct =
    typeof meta.confidence === "number" ? Math.round(meta.confidence * 100) : null;

  const copyText = async (text, setter) => {
    try {
      await navigator.clipboard.writeText(text);
      setter(true);
      setTimeout(() => setter(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  return (
    <div className={`message-row ${isUser ? "user" : "assistant"} animate-in`}>
      <div className={`msg-avatar ${isUser ? "user" : "assistant"}`}>
        {isUser ? <User size={17} /> : <Bot size={18} />}
      </div>

      <div className="msg-content-col">
        <div className="msg-sender-line">
          <span className="msg-sender-name">{isUser ? "You" : "Alcott AI Mentor"}</span>
          <span className="msg-timestamp">{formatTime(message.timestamp)}</span>
        </div>

        <div className={`message-bubble ${isUser ? "user" : "assistant"} ${meta.is_fallback ? "fallback" : ""}`}>
          {meta.is_fallback && (
            <div className="fallback-banner">
              <AlertCircle size={14} />
              <span>Out-of-scope / Low confidence match</span>
            </div>
          )}

          {meta.is_followup && (
            <div className="followup-banner">
              <CornerDownRight size={14} />
              <span>Contextual Follow-up</span>
            </div>
          )}

          <div className="msg-text">{renderFormattedText(message.content)}</div>

          {!isUser && meta.example && (
            <div className="code-example-card">
              <div className="code-example-header">
                <span className="code-label">
                  <Code2 size={14} />
                  Practical Example
                </span>
                <button
                  className="copy-mini-btn"
                  onClick={() => copyText(meta.example, setCopiedCode)}
                  title="Copy example"
                >
                  {copiedCode ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copiedCode ? "Copied" : "Copy"}</span>
                </button>
              </div>
              <pre>
                <code>{meta.example}</code>
              </pre>
            </div>
          )}

          {!isUser && (
            <div className="msg-meta-bar">
              {meta.topic && (
                <span className="meta-pill topic">
                  <Tag size={12} />
                  {meta.topic}
                </span>
              )}
              {confidencePct !== null && (
                <span
                  className={`meta-pill confidence ${
                    confidencePct >= 65 ? "high" : confidencePct >= 30 ? "med" : "low"
                  }`}
                >
                  <Gauge size={12} />
                  {confidencePct}% match
                </span>
              )}
              {meta.sentiment && (
                <span className={`meta-pill sentiment ${meta.sentiment}`}>
                  <Smile size={12} />
                  {meta.sentiment}
                </span>
              )}
              <button
                className="copy-answer-btn"
                onClick={() => copyText(message.content, setCopiedAnswer)}
                title="Copy response"
              >
                {copiedAnswer ? <Check size={13} /> : <Copy size={13} />}
              </button>
            </div>
          )}
        </div>

        {!isUser && isLatestAssistant && (
          <div className="post-answer-actions">
            {!meta.is_fallback && meta.topic && meta.topic !== "General Assistant" && (
              <div className="followup-quick-row">
                <button
                  className="followup-chip"
                  onClick={() => onQuickFollowup("Can you explain that again?")}
                >
                  <RefreshCw size={13} />
                  Explain simpler
                </button>
                <button
                  className="followup-chip"
                  onClick={() => onQuickFollowup("Give me an example")}
                >
                  <Lightbulb size={13} />
                  Show example
                </button>
                <button
                  className="followup-chip"
                  onClick={() => onQuickFollowup("Tell me more about it")}
                >
                  <Sparkles size={13} />
                  Tell me more
                </button>
              </div>
            )}

            {Array.isArray(meta.suggestions) && meta.suggestions.length > 0 && (
              <div className="suggestions-row">
                <span className="suggestions-label">
                  <HelpCircle size={12} />
                  Related doubts:
                </span>
                {meta.suggestions.map((q) => (
                  <button
                    key={q}
                    className="suggestion-chip"
                    onClick={() => onAskSuggestion(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
