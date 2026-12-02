"""End-to-end tests for NLP pipeline, chatbot engine, and Flask REST API."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path):
    """Create an isolated Flask test client using temporary JSON storage files."""
    flask_app = create_app(
        conversations_path=tmp_path / "conversations.json",
        analytics_path=tmp_path / "analytics_logs.json",
    )
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_health_and_topics(client):
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health = health_res.get_json()
    assert health["status"] == "healthy"
    assert health["task_id"] == "AI-LT-006"
    assert health["knowledge_base"]["total_faqs"] >= 70
    assert len(health["knowledge_base"]["topics"]) >= 7

    topics_res = client.get("/api/topics")
    assert topics_res.status_code == 200
    topics_data = topics_res.get_json()
    assert len(topics_data["topics"]) >= 7
    for topic in topics_data["topics"]:
        assert topic["count"] >= 10


def test_empty_and_invalid_chat_requests(client):
    res_empty = client.post("/api/chat", json={"message": "   "})
    assert res_empty.status_code == 400
    assert "error" in res_empty.get_json()

    res_bad = client.post("/api/chat", data="not json", content_type="text/plain")
    assert res_bad.status_code == 400


@pytest.mark.parametrize(
    "query,expected_topic,expected_keyword",
    [
        ("What is Python?", "Python Programming", "guido"),
        ("Explain Python data types.", "Python Programming", "int"),
        ("What is Machine Learning?", "Machine Learning", "patterns"),
        ("What is supervised learning?", "Machine Learning", "labeled"),
        ("What is Deep Learning?", "Deep Learning", "neural"),
        ("What is a neural network?", "Deep Learning", "weight"),
        ("What is NLP?", "Natural Language Processing", "language"),
        ("What is tokenization?", "Natural Language Processing", "tokens"),
        ("What is Data Science?", "Data Science", "interdisciplinary"),
        ("What is EDA?", "Data Science", "exploratory"),
        ("Is this internship free?", "Internship & Career", "data alcott"),
    ],
)
def test_required_domain_questions(client, query: str, expected_topic: str, expected_keyword: str):
    res = client.post("/api/chat", json={"message": query})
    assert res.status_code == 200
    data = res.get_json()
    assert data["is_fallback"] is False
    assert data["topic"] == expected_topic
    assert data["confidence"] >= 0.22
    assert expected_keyword in data["reply"].lower()


def test_greeting_followup_and_unknown_fallback(client):
    # 1. Greeting
    res_greet = client.post("/api/chat", json={"message": "Hello!"})
    assert res_greet.status_code == 200
    greet = res_greet.get_json()
    assert greet["intent"] == "greeting"
    sid = greet["session_id"]

    # 2. Ask a technical question
    res_q = client.post("/api/chat", json={"message": "What is tokenization?", "session_id": sid})
    assert res_q.status_code == 200
    q_data = res_q.get_json()
    assert q_data["topic"] == "Natural Language Processing"

    # 3. Follow-up question using prior context
    res_follow = client.post(
        "/api/chat",
        json={"message": "Can you explain that again?", "session_id": sid},
    )
    assert res_follow.status_code == 200
    follow = res_follow.get_json()
    assert follow["is_followup"] is True
    assert follow["topic"] == "Natural Language Processing"
    assert follow["is_fallback"] is False

    # 3b. Independent question containing "this" should not hijack prior context
    res_eda = client.post("/api/chat", json={"message": "What is EDA?", "session_id": sid}).get_json()
    assert res_eda["topic"] == "Data Science"
    res_free = client.post(
        "/api/chat", json={"message": "Is this internship free?", "session_id": sid}
    ).get_json()
    assert res_free["topic"] == "Internship & Career"

    # 3c. Pronoun follow-up ("What are its types?") should use prior context
    client.post("/api/chat", json={"message": "What is Machine Learning?", "session_id": sid})
    res_types = client.post(
        "/api/chat", json={"message": "What are its types?", "session_id": sid}
    ).get_json()
    assert res_types["topic"] == "Machine Learning"
    assert res_types["is_followup"] is True

    # 4. Unknown question -> fallback
    res_unknown = client.post(
        "/api/chat",
        json={"message": "What is quantum computing?", "session_id": sid},
    )
    assert res_unknown.status_code == 200
    unknown = res_unknown.get_json()
    assert unknown["is_fallback"] is True
    assert unknown["topic"] == "Unknown"


def test_sentiment_and_multilingual_support(client):
    # Negative/confused sentiment
    res_neg = client.post(
        "/api/chat",
        json={"message": "I am so confused and frustrated about overfitting, help!"},
    )
    assert res_neg.status_code == 200
    neg = res_neg.get_json()
    assert neg["sentiment"] == "negative"
    assert "no worries" in neg["reply"].lower()
    assert neg["topic"] == "Machine Learning"

    # Tamil query
    res_ta = client.post("/api/chat", json={"message": "பைத்தான் என்றால் என்ன?"})
    assert res_ta.status_code == 200
    ta = res_ta.get_json()
    assert ta["language"] == "ta"
    assert ta["topic"] == "Python Programming"
    assert ta["is_fallback"] is False

    # Hindi query
    res_hi = client.post("/api/chat", json={"message": "मशीन लर्निंग क्या है?"})
    assert res_hi.status_code == 200
    hi = res_hi.get_json()
    assert hi["language"] == "hi"
    assert hi["topic"] == "Machine Learning"
    assert hi["is_fallback"] is False


def test_history_and_analytics_lifecycle(client):
    r1 = client.post("/api/chat", json={"message": "What is Python?"}).get_json()
    sid = r1["session_id"]
    client.post("/api/chat", json={"message": "What is quantum computing?", "session_id": sid})

    hist_res = client.get(f"/api/history?session_id={sid}")
    assert hist_res.status_code == 200
    hist = hist_res.get_json()
    assert len(hist["session"]["messages"]) == 4  # 2 user + 2 assistant

    analytics_res = client.get("/api/analytics")
    assert analytics_res.status_code == 200
    analytics = analytics_res.get_json()
    assert analytics["total_queries"] == 2
    assert analytics["successful_answers"] == 1
    assert analytics["unknown_questions_count"] == 1
    assert analytics["total_conversations"] >= 1

    del_res = client.delete(f"/api/history?session_id={sid}")
    assert del_res.status_code == 200
    assert client.get(f"/api/history?session_id={sid}").status_code == 404
