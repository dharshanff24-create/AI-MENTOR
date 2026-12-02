import React from "react";
import { Bot } from "lucide-react";

export default function TypingIndicator() {
  return (
    <div className="message-row assistant animate-in">
      <div className="msg-avatar assistant">
        <Bot size={18} />
      </div>
      <div className="message-bubble assistant typing-bubble" aria-label="Assistant is thinking">
        <div className="typing-dots">
          <span />
          <span />
          <span />
        </div>
        <span className="typing-text">Analyzing doubt with NLP...</span>
      </div>
    </div>
  );
}
