import React from "react";
import { ArrowRight, BookOpen } from "lucide-react";

export default function TopicsExplorer({ topics, onAskQuestion }) {
  return (
    <div className="dashboard-page animate-in">
      <div className="dashboard-header">
        <div>
          <h2>Knowledge Base Explorer</h2>
          <p>
            Browse curated FAQ topics indexed by the Python TF-IDF + Cosine Similarity engine. Click
            any question to ask it live.
          </p>
        </div>
      </div>

      <div className="topics-grid">
        {topics.map((topic) => (
          <div key={topic.topic} className="topic-explorer-card">
            <div className="topic-explorer-head">
              <div className="topic-explorer-title">
                <BookOpen size={17} />
                <h3>{topic.topic}</h3>
              </div>
              <span className="faq-count-badge">{topic.count} FAQs</span>
            </div>

            <div className="topic-questions-list">
              {(topic.sample_questions || []).map((q) => (
                <button
                  key={q}
                  className="topic-question-btn"
                  onClick={() => onAskQuestion(q)}
                >
                  <span>{q}</span>
                  <ArrowRight size={14} />
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
