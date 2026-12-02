"""Flask REST API entry point for AI Doubt Clarification Assistant."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request

# Ensure backend directory is on sys.path regardless of working directory.
_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from chatbot.engine import DoubtAssistantEngine  # noqa: E402

try:
    from flask_cors import CORS  # type: ignore
except ImportError:
    CORS = None


def create_app(
    *,
    kb_path: str | Path | None = None,
    conversations_path: str | Path | None = None,
    analytics_path: str | Path | None = None,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False

    if CORS is not None:
        CORS(app, resources={r"/api/*": {"origins": "*"}})

    @app.after_request
    def _ensure_cors_headers(response):
        response.headers.setdefault("Access-Control-Allow-Origin", "*")
        response.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization")
        response.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        return response

    engine = DoubtAssistantEngine(
        kb_path=kb_path,
        conversations_path=conversations_path,
        analytics_path=analytics_path,
    )
    app.extensions["doubt_engine"] = engine

    @app.get("/api/health")
    def health():
        return jsonify(engine.get_health()), 200

    @app.get("/api/topics")
    def topics():
        return (
            jsonify(
                {
                    "topics": engine.kb_manager.get_topic_summary(),
                    "suggested_questions": engine.kb_manager.get_suggested_questions(limit=8),
                }
            ),
            200,
        )

    @app.post("/api/conversations")
    def create_conversation():
        payload = request.get_json(silent=True) or {}
        language = payload.get("language", "en")
        if language not in {"en", "ta", "hi"}:
            language = "en"
        session = engine.context_manager.create_session(language=language)
        return jsonify({"session": session}), 201

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Message cannot be empty."}), 400

        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            return jsonify({"error": "session_id must be a string."}), 400

        language = payload.get("language")
        if language is not None and language not in {"en", "ta", "hi"}:
            language = "en"

        result = engine.process_message(
            message=message,
            session_id=session_id,
            preferred_language=language,
        )
        return jsonify(result), 200

    @app.get("/api/history")
    def get_history():
        session_id = request.args.get("session_id")
        sessions = engine.context_manager.list_sessions()

        if session_id:
            session = engine.context_manager.get_session(session_id)
            if session is None:
                return jsonify({"error": "Conversation not found.", "sessions": sessions}), 404
            return jsonify({"session": session, "sessions": sessions}), 200

        # Return latest session if any exists, along with all session summaries.
        active_session = None
        if sessions:
            active_session = engine.context_manager.get_session(sessions[0]["session_id"])
        return jsonify({"session": active_session, "sessions": sessions}), 200

    @app.delete("/api/history")
    def delete_history():
        session_id = request.args.get("session_id")
        clear_all = request.args.get("all", "false").lower() == "true"

        if clear_all or not session_id:
            cleared_count = engine.context_manager.clear_all_sessions()
            return (
                jsonify(
                    {
                        "message": "All conversation history cleared.",
                        "cleared_count": cleared_count,
                    }
                ),
                200,
            )

        deleted = engine.context_manager.clear_session(session_id)
        if not deleted:
            return jsonify({"error": "Conversation session not found."}), 404
        return (
            jsonify(
                {
                    "message": f"Conversation {session_id} cleared.",
                    "session_id": session_id,
                }
            ),
            200,
        )

    @app.get("/api/analytics")
    def get_analytics():
        summary = engine.analytics_logger.get_summary(
            total_conversations=engine.context_manager.count_sessions()
        )
        summary["knowledge_base_size"] = len(engine.kb_manager.get_all_faqs())
        summary["total_topics"] = len(engine.kb_manager.get_topics())
        return jsonify(summary), 200

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "Endpoint not found."}), 404

    @app.errorhandler(500)
    def internal_error(_err):
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
