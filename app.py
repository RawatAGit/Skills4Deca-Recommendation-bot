#!/usr/bin/env python3
"""Skills4Deca recommendation backend (DeepSeek single-call cached context).

Endpoints:
    GET  /api/health
    POST /api/recommend          {"query": str, "top_k"?: int}
    POST /api/chat               {"messages": [...], "query"?: str,
                                  "recommended_ids"?: [...], "related_ids"?: [...]}
    GET  /api/visualization_data
    GET  /  and  /<path:path>  (built React frontend)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional

from flask import Flask, Response, jsonify, request, send_from_directory

from backend.advisor import chat, normalise_chat_messages, recommend
from backend.catalog import Catalog
from backend.config import (
    COURSES_PATH,
    LOG_DIR,
    MAX_QUERY_CHARS,
    VISUALIZATION_PATH,
    clamp_top_k,
    get_settings,
)
from backend.llm_client import LLMConfigurationError, LLMInvocationError

# ============================================================================
# Logging
# ============================================================================

os.makedirs(LOG_DIR, exist_ok=True)
log_file = os.path.join(LOG_DIR, "course_recommendation.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)

# ============================================================================
# Startup state
# ============================================================================

CATALOG: Optional[Catalog] = None
VISUALIZATION_CACHE: Optional[Dict[str, Any]] = None


def load_catalog() -> Optional[Catalog]:
    try:
        catalog = Catalog.load(COURSES_PATH)
        logging.info("Loaded %s courses from %s", len(catalog.records), COURSES_PATH)
        return catalog
    except Exception as exc:  # pragma: no cover - startup guard
        logging.error("Failed to load course metadata: %s", exc, exc_info=True)
        return None


def load_visualization() -> Optional[Dict[str, Any]]:
    if not os.path.exists(VISUALIZATION_PATH):
        logging.warning("Visualization dataset not found at %s", VISUALIZATION_PATH)
        return None
    try:
        with open(VISUALIZATION_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        logging.info(
            "Loaded visualization dataset (%s points).",
            len(data.get("plot_data", [])),
        )
        return data
    except Exception as exc:  # pragma: no cover - startup guard
        logging.error("Failed to load visualization dataset: %s", exc)
        return None


def initialize_app() -> None:
    global CATALOG, VISUALIZATION_CACHE
    settings = get_settings()
    logging.info("=" * 72)
    logging.info("Skills4Deca Course Recommendation System - Starting Up")
    logging.info("=" * 72)
    CATALOG = load_catalog()
    VISUALIZATION_CACHE = load_visualization()
    logging.info("DeepSeek configured: %s", settings.deepseek_configured)
    logging.info("Catalog loaded: %s", len(CATALOG.records) if CATALOG else 0)
    logging.info("Visualization cached: %s", VISUALIZATION_CACHE is not None)
    logging.info("=" * 72)


initialize_app()

# ============================================================================
# Flask app
# ============================================================================

folder_path = os.path.dirname(os.path.abspath(__file__))
static_folder_candidates = [
    os.path.join(folder_path, "static"),
    os.path.join(folder_path, "react-frontend", "dist"),
]
static_folder = next(
    (
        candidate
        for candidate in static_folder_candidates
        if os.path.exists(candidate)
    ),
    os.path.join(folder_path, "static"),
)

# Register no automatic static route: ``static_url_path=""`` would create a
# ``/<path:filename>`` rule that shadows the SPA catch-all below (breaking
# direct deep links such as /visualization).  Assets are served explicitly by
# ``serve_frontend`` instead.
app = Flask(__name__, static_folder=None)
app.static_folder = static_folder
# No CORS: the SPA is same-origin (Vite proxies /api in dev), so other sites
# cannot spend the DeepSeek balance from a browser.

# ============================================================================
# Helpers
# ============================================================================


def _error_response(message: str, status: int) -> Response:
    return jsonify({"error": message}), status


class _RateLimiter:
    """In-memory sliding-window limit per client IP (single-process deploys)."""

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > window_s:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True


_rate_limiter = _RateLimiter()


def _client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr or "unknown"


def _rate_limited() -> bool:
    limit = get_settings().rate_limit_per_minute
    return not _rate_limiter.allow(_client_ip(), limit)


def _id_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str)][:20]


def _call_llm(action):
    """Run an LLM-backed action and map failures to HTTP errors."""

    if CATALOG is None:
        return _error_response("Course catalog is not loaded.", 503)
    try:
        return jsonify(action()), 200
    except LLMConfigurationError as exc:
        logging.error("DeepSeek is not configured: %s", exc)
        return _error_response(str(exc), 503)
    except LLMInvocationError as exc:
        logging.error("LLM invocation failed: %s", exc)
        return _error_response(
            "The AI service is temporarily unavailable. Please try again.", 502
        )
    except Exception as exc:  # pragma: no cover - unexpected failure
        logging.error("Request failed: %s", exc, exc_info=True)
        return _error_response("Internal server error", 500)


# ============================================================================
# Routes
# ============================================================================


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    """Serve the React frontend or static assets."""

    if path.startswith("api/"):
        return jsonify({"error": "API endpoint not found"}), 404

    if not os.path.exists(app.static_folder):
        return (
            jsonify(
                {
                    "error": "Frontend build not found.",
                    "static_folder": app.static_folder,
                    "message": (
                        "Run 'cd react-frontend && npm run build' to build the "
                        "frontend."
                    ),
                }
            ),
            500,
        )

    if path and os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/health")
def health_check():
    """Health check endpoint (never requires a live API key)."""

    settings = get_settings()
    return jsonify(
        {
            "status": "healthy",
            "provider": "deepseek",
            "model": settings.deepseek_model,
            "deepseek_configured": settings.deepseek_configured,
            "course_metadata_loaded": len(CATALOG.records) if CATALOG else 0,
            "visualization_cached": VISUALIZATION_CACHE is not None,
        }
    )


@app.route("/api/recommend", methods=["POST"])
def recommend_courses():
    """Recommend courses plus related suggestions for a learning goal."""

    data = request.get_json(silent=True) or {}
    query = str(data.get("query") or "").strip()
    if not query:
        return _error_response("Query parameter is required.", 400)
    if len(query) > MAX_QUERY_CHARS:
        return _error_response(
            f"Query is too long (max {MAX_QUERY_CHARS} characters).", 400
        )
    if _rate_limited():
        return _error_response("Too many requests. Please wait a minute.", 429)

    top_k = clamp_top_k(data.get("top_k"))
    return _call_llm(lambda: recommend(CATALOG, query, top_k=top_k))


@app.route("/api/chat", methods=["POST"])
def chat_followup():
    """Answer follow-up questions about the catalog and the last results."""

    data = request.get_json(silent=True) or {}
    try:
        messages = normalise_chat_messages(data.get("messages"))
    except ValueError as exc:
        return _error_response(str(exc), 400)
    if _rate_limited():
        return _error_response("Too many requests. Please wait a minute.", 429)

    query = str(data.get("query") or "").strip()[:MAX_QUERY_CHARS]
    return _call_llm(
        lambda: chat(
            CATALOG,
            messages,
            query=query,
            recommended_ids=_id_list(data.get("recommended_ids")),
            related_ids=_id_list(data.get("related_ids")),
        )
    )


@app.route("/api/visualization_data", methods=["GET"])
def get_visualization_data():
    """Serve the unchanged precomputed UMAP visualization data."""

    if not VISUALIZATION_CACHE:
        return (
            jsonify(
                {
                    "error": "Visualization data not available.",
                    "message": "visualization_data_precomputed.json is missing.",
                }
            ),
            404,
        )

    try:
        response_data = {
            "plot_data": VISUALIZATION_CACHE.get("plot_data", []),
            "model": VISUALIZATION_CACHE.get("model", "unknown"),
            "total_points": VISUALIZATION_CACHE.get("total_points", 0),
            "reduction_method": VISUALIZATION_CACHE.get("reduction_method", "unknown"),
            "umap_params": VISUALIZATION_CACHE.get("umap_params", {}),
            "universities": VISUALIZATION_CACHE.get("universities", []),
            "generated_at": VISUALIZATION_CACHE.get("generated_at"),
            "performance": {
                "cached": True,
                "response_time_ms": "< 50ms",
            },
        }
        logging.info("Served %s visualization points", len(response_data["plot_data"]))
        return jsonify(response_data)
    except Exception as exc:  # pragma: no cover
        logging.error("Error serving visualization data: %s", exc)
        return jsonify({"error": "Failed to serve visualization data"}), 500


# ============================================================================
# Main entry point
# ============================================================================


if __name__ == "__main__":
    port = get_settings().port
    logging.info("Starting Flask server on port %s...", port)
    app.run(host="0.0.0.0", port=port, debug=False)
