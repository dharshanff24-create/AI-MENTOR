import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Globe,
  HelpCircle,
  MessageSquare,
  RefreshCw,
  Smile,
  TrendingUp,
} from "lucide-react";
import { api } from "../api/client";

export default function AnalyticsDashboard() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const fetchAnalytics = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getAnalytics();
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAnalytics();
  }, []);

  if (loading && !data) {
    return (
      <div className="dashboard-page">
        <div className="dashboard-loading">Loading live analytics from Flask backend...</div>
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="dashboard-page">
        <div className="error-banner">
          <AlertTriangle size={18} />
          <span>{error}</span>
          <button onClick={fetchAnalytics}>Retry</button>
        </div>
      </div>
    );
  }

  const maxTopicCount = Math.max(1, ...(data?.top_topics || []).map((t) => t.count));
  const sentiments = data?.sentiment_breakdown || { positive: 0, neutral: 0, negative: 0 };
  const languages = data?.language_breakdown || { en: 0, ta: 0, hi: 0 };

  return (
    <div className="dashboard-page animate-in">
      <div className="dashboard-header">
        <div>
          <h2>Admin Analytics Dashboard</h2>
          <p>Real-time NLP matching metrics, topic demand, sentiment, and unanswered query logs.</p>
        </div>
        <button className="refresh-btn" onClick={fetchAnalytics} disabled={loading}>
          <RefreshCw size={15} className={loading ? "spin" : ""} />
          <span>{loading ? "Refreshing..." : "Refresh Data"}</span>
        </button>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-icon blue">
            <MessageSquare size={20} />
          </div>
          <div>
            <div className="kpi-label">Total Queries</div>
            <div className="kpi-value">{data.total_queries}</div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon purple">
            <Activity size={20} />
          </div>
          <div>
            <div className="kpi-label">Total Conversations</div>
            <div className="kpi-value">{data.total_conversations}</div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon green">
            <CheckCircle2 size={20} />
          </div>
          <div>
            <div className="kpi-label">Successful Answer Rate</div>
            <div className="kpi-value">{data.success_rate}%</div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon amber">
            <HelpCircle size={20} />
          </div>
          <div>
            <div className="kpi-label">Unknown Questions</div>
            <div className="kpi-value">{data.unknown_questions_count}</div>
          </div>
        </div>
      </div>

      <div className="analytics-two-col">
        <section className="panel-card">
          <div className="panel-title">
            <TrendingUp size={17} />
            <h3>Most Frequently Asked Topics</h3>
          </div>
          {data.top_topics.length === 0 ? (
            <p className="panel-empty">No topic queries recorded yet. Ask a few questions in Chat!</p>
          ) : (
            <div className="topic-bars">
              {data.top_topics.map((item) => (
                <div key={item.topic} className="topic-bar-row">
                  <div className="topic-bar-labels">
                    <span>{item.topic}</span>
                    <strong>{item.count}</strong>
                  </div>
                  <div className="topic-bar-track">
                    <div
                      className="topic-bar-fill"
                      style={{ width: `${Math.round((item.count / maxTopicCount) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="panel-card">
          <div className="panel-title">
            <Smile size={17} />
            <h3>Sentiment & Language Distribution</h3>
          </div>
          <div className="split-stats">
            <div className="mini-stat-group">
              <h4>Sentiment Breakdown</h4>
              <div className="stat-chip-row">
                <span className="stat-chip pos">Positive: {sentiments.positive || 0}</span>
                <span className="stat-chip neu">Neutral: {sentiments.neutral || 0}</span>
                <span className="stat-chip neg">Negative: {sentiments.negative || 0}</span>
              </div>
            </div>
            <div className="mini-stat-group">
              <h4>
                <Globe size={14} /> Languages Used
              </h4>
              <div className="stat-chip-row">
                <span className="stat-chip">English: {languages.en || 0}</span>
                <span className="stat-chip">Tamil: {languages.ta || 0}</span>
                <span className="stat-chip">Hindi: {languages.hi || 0}</span>
              </div>
            </div>
            <div className="mini-stat-group">
              <h4>Pipeline Performance</h4>
              <div className="stat-chip-row">
                <span className="stat-chip">
                  Avg Confidence: {Math.round((data.average_confidence || 0) * 100)}%
                </span>
                <span className="stat-chip">Avg Latency: {data.average_response_ms || 0} ms</span>
              </div>
            </div>
          </div>
        </section>
      </div>

      <div className="analytics-two-col">
        <section className="panel-card">
          <div className="panel-title">
            <AlertTriangle size={17} />
            <h3>Unknown / Unanswered Questions</h3>
          </div>
          {data.unknown_questions.length === 0 ? (
            <p className="panel-empty">No unanswered questions logged yet.</p>
          ) : (
            <div className="table-wrap">
              <table className="analytics-table">
                <thead>
                  <tr>
                    <th>Query</th>
                    <th>Confidence</th>
                    <th>Lang</th>
                  </tr>
                </thead>
                <tbody>
                  {data.unknown_questions.map((item) => (
                    <tr key={item.id}>
                      <td>{item.query}</td>
                      <td>{Math.round(item.confidence * 100)}%</td>
                      <td>{item.language.toUpperCase()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="panel-card">
          <div className="panel-title">
            <Clock size={17} />
            <h3>Recent Query Activity</h3>
          </div>
          {data.recent_activity.length === 0 ? (
            <p className="panel-empty">No recent activity yet.</p>
          ) : (
            <div className="table-wrap">
              <table className="analytics-table">
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>Matched Topic</th>
                    <th>Score</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {data.recent_activity.map((item) => (
                    <tr key={item.id}>
                      <td className="truncate-cell" title={item.user_query}>
                        {item.user_query}
                      </td>
                      <td>{item.matched_topic}</td>
                      <td>{Math.round(item.confidence * 100)}%</td>
                      <td>
                        <span className={`status-pill ${item.answered ? "ok" : "miss"}`}>
                          {item.answered ? "Answered" : "Fallback"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
