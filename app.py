#!/usr/bin/env python3
"""Skills4Deca recommendation backend (DeepSeek, two selectable pipelines).

Endpoints:
    GET  /api/health
    POST /api/recommend  (legacy alias: /api/recommend_multi)
    GET|POST /api/recommend_multi_stream  (SSE)
    GET  /api/visualization_data
    GET  /  and  /<path:path>  (built React frontend)

The React frontend is untouched; both pipelines emit the exact progress steps
that ``SearchProgress.tsx`` expects (step ids 0, 1, 2, then ``complete``).
"""

from __future__ import annotations

import json
import logging
import os
import time
from queue import Queue
from threading import Thread
from typing import Any, Dict, Optional

from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_from_directory,
    stream_with_context,
)
from flask_cors import CORS

from backend.catalog import Catalog, load_course_tree
from backend.config import (
    COURSES_PATH,
    LOG_DIR,
    PIPELINE_MODES,
    TREE_PATH,
    VISUALIZATION_PATH,
    clamp_top_k,
    get_settings,
    parse_bool,
    validate_mode,
)
from backend.llm_client import LLMConfigurationError, LLMInvocationError
from backend.pipelines import run_pipeline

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
COURSE_TREE: Optional[Dict[str, Any]] = None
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
    global CATALOG, COURSE_TREE, VISUALIZATION_CACHE
    settings = get_settings()
    logging.info("=" * 72)
    logging.info("Skills4Deca Course Recommendation System - Starting Up")
    logging.info("=" * 72)
    CATALOG = load_catalog()
    COURSE_TREE = load_course_tree(TREE_PATH)
    if COURSE_TREE is None:
        logging.warning(
            "course_tree.json not found; agentic_tree mode is unavailable until "
            "'python scripts/build_course_tree.py' is run."
        )
    VISUALIZATION_CACHE = load_visualization()
    logging.info("Pipeline mode: %s", settings.pipeline_mode)
    logging.info("DeepSeek configured: %s", settings.deepseek_configured)
    logging.info("Catalog loaded: %s", len(CATALOG.records) if CATALOG else 0)
    logging.info("Tree loaded: %s", COURSE_TREE is not None)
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
CORS(app)

# ============================================================================
# Helpers
# ============================================================================


def sse_message(payload: Dict[str, Any]) -> str:
    """Format a payload as an SSE data message with a millisecond timestamp."""

    message = dict(payload)
    message.setdefault("timestamp", int(time.time() * 1000))
    return f"data: {json.dumps(message)}\n\n"


def _request_mode(data: Dict[str, Any]) -> str:
    raw = data.get("mode")
    if isinstance(raw, str) and raw.strip():
        return validate_mode(raw)
    return validate_mode(get_settings().pipeline_mode)


def _error_response(message: str, status: int) -> Response:
    return jsonify({"error": message}), status


def _run(query: str, top_k: int, use_explanation: bool, mode: str, on_event=None):
    if CATALOG is None:
        raise RuntimeError("Course catalog is not loaded.")
    return run_pipeline(
        mode=mode,
        query=query,
        catalog=CATALOG,
        course_tree=COURSE_TREE,
        top_k=top_k,
        use_explanation=use_explanation,
        on_event=on_event,
    )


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
            "pipeline_mode": settings.pipeline_mode,
            "available_modes": list(PIPELINE_MODES),
            "api_keys_configured": {
                "deepseek": settings.deepseek_configured,
            },
            "clients_initialized": {
                "deepseek": settings.deepseek_configured,
            },
            "course_metadata_loaded": len(CATALOG.records) if CATALOG else 0,
            "tree_loaded": COURSE_TREE is not None,
            "visualization_cached": VISUALIZATION_CACHE is not None,
            "models": {
                "llm": settings.deepseek_model,
            },
        }
    )


@app.route("/api/recommend", methods=["POST"])
@app.route("/api/recommend_multi", methods=["POST"])  # legacy alias
def recommend_courses():
    """Synchronous recommendation endpoint."""

    data = request.get_json(force=True, silent=True) or {}
    query = str(data.get("query") or data.get("prompt") or "").strip()
    if not query:
        return _error_response("Query parameter is required.", 400)

    top_k = clamp_top_k(data.get("top_k"))
    use_explanation = parse_bool(data.get("use_explanation"), default=True)

    try:
        mode = _request_mode(data)
    except ValueError as exc:
        return _error_response(str(exc), 400)

    try:
        result = _run(query, top_k, use_explanation, mode)
        return jsonify(result), 200
    except LLMConfigurationError as exc:
        logging.error("DeepSeek is not configured: %s", exc)
        return _error_response(str(exc), 503)
    except LLMInvocationError as exc:
        logging.error("LLM invocation failed: %s", exc)
        return _error_response(str(exc), 502)
    except ValueError as exc:
        logging.error("Invalid recommendation request: %s", exc)
        return _error_response(str(exc), 400)
    except Exception as exc:  # pragma: no cover - unexpected failure
        logging.error("Recommendation failed: %s", exc, exc_info=True)
        return _error_response("Internal server error", 500)


@app.route("/api/recommend_multi_stream", methods=["GET", "POST"])
def recommend_courses_stream():
    """SSE recommendation endpoint used by ``SearchProgress.tsx``."""

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
    else:
        data = request.args.to_dict() if request.args else {}

    query = str(data.get("query") or data.get("prompt") or "").strip()
    if not query:
        return _error_response("Query parameter is required.", 400)

    top_k = clamp_top_k(data.get("top_k"))
    use_explanation = parse_bool(data.get("use_explanation"), default=True)

    try:
        mode = _request_mode(data)
    except ValueError as exc:
        return _error_response(str(exc), 400)

    def generate_progress():
        events: "Queue[Optional[Dict[str, Any]]]" = Queue()
        outcome: Dict[str, Any] = {}

        def on_event(event: Dict[str, Any]) -> None:
            events.put(event)

        def worker() -> None:
            try:
                outcome["result"] = _run(
                    query, top_k, use_explanation, mode, on_event=on_event
                )
            except Exception as exc:  # forwarded to the SSE stream
                outcome["error"] = exc
            finally:
                events.put(None)

        Thread(target=worker, daemon=True).start()

        while True:
            event = events.get()
            if event is None:
                break
            yield sse_message(event)
            if event.get("status") == "starting":
                yield ": keep-alive\n\n"

        if "error" in outcome:
            error = outcome["error"]
            logging.error("Streaming recommendation failed: %s", error)
            yield sse_message({"type": "error", "error": str(error)})
            return

        result = outcome.get("result", {})
        payload = {"type": "complete", "status": "success"}
        payload.update(result)
        yield sse_message(payload)

    return Response(
        stream_with_context(generate_progress()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/visualization_data", methods=["GET"])
def get_visualization_data():
    """Serve the unchanged precomputed UMAP visualization data."""

    if not VISUALIZATION_CACHE:
        return (
            jsonify(
                {
                    "error": "Visualization data not available.",
                    "message": "Run 'python generate_visualization_data.py' to create it.",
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
