"""Flask REST + SSE contract tests (mocked DeepSeek, no network)."""

from __future__ import annotations

import json

import pytest

import app as app_module
from backend import pipelines
from conftest import FakeLLM, selection_response, scout_response

REQUIRED_RECOMMENDATION_KEYS = {
    "course_id",
    "course_title",
    "university",
    "university_short",
    "description",
    "course_summary",
    "reranker_score",
    "llm_relevance_score",
    "llm_selection_reason",
    "explanation",
    "theme_match",
    "subtopic_coverage",
    "topics_covered",
    "matched_concepts",
}


@pytest.fixture(autouse=True)
def _reset_llm_override():
    yield
    pipelines.set_llm_override(None)


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def _events(response):
    text = response.get_data(as_text=True)
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "healthy"
    assert payload["provider"] == "deepseek"
    assert payload["pipeline_mode"] in {"cached_context", "agentic_tree"}
    assert payload["available_modes"] == ["cached_context", "agentic_tree"]
    assert payload["course_metadata_loaded"] == 49
    assert payload["tree_loaded"] is True
    assert payload["models"]["llm"]


def test_health_reflects_dynamic_pipeline_mode(client, monkeypatch):
    monkeypatch.setenv("PIPELINE_MODE", "agentic_tree")
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["pipeline_mode"] == "agentic_tree"


def test_recommend_requires_query(client):
    response = client.post("/api/recommend", json={"query": "   "})
    assert response.status_code == 400
    assert response.get_json()["error"] == "Query parameter is required."


def test_recommend_cached_context(client):
    pipelines.set_llm_override(FakeLLM([selection_response()]))

    response = client.post(
        "/api/recommend",
        json={
            "query": "solar energy systems",
            "top_k": 5,
            "use_explanation": True,
            "mode": "cached_context",
        },
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["pipeline_mode"] == "cached_context"
    assert payload["search_method"] == "Single-Call Cached Long-Context (DeepSeek)"
    assert payload["total_results"] == 1
    assert payload["usage"]["total_llm_calls"] == 1
    recommendation = payload["recommendations"][0]
    assert REQUIRED_RECOMMENDATION_KEYS.issubset(recommendation.keys())
    assert recommendation["reranker_score"] == recommendation["llm_relevance_score"]
    assert recommendation["theme_match"] == recommendation["subtopic_coverage"]


def test_recommend_agentic_tree_legacy_alias(client):
    pipelines.set_llm_override(FakeLLM([scout_response(in_domain=True, refs=["C01"]), selection_response()]))

    response = client.post(
        "/api/recommend_multi",
        json={"query": "BIM for construction", "mode": "agentic_tree", "top_k": 3},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["pipeline_mode"] == "agentic_tree"
    assert payload["usage"]["total_llm_calls"] == 2
    assert payload["agent_trace"]["short_circuited"] is False
    assert REQUIRED_RECOMMENDATION_KEYS.issubset(
        payload["recommendations"][0].keys()
    )


def test_recommend_rejects_unknown_mode(client):
    response = client.post(
        "/api/recommend", json={"query": "BIM", "mode": "not_a_mode"}
    )
    assert response.status_code == 400
    assert "Unknown pipeline mode" in response.get_json()["error"]


def test_stream_get_emits_progress_and_complete(client):
    pipelines.set_llm_override(FakeLLM([selection_response()]))

    response = client.get(
        "/api/recommend_multi_stream",
        query_string={"query": "solar", "use_explanation": "true", "top_k": "5"},
    )

    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"
    events = _events(response)

    progress = [event for event in events if event.get("type") == "progress"]
    for step_id in (0, 1, 2):
        statuses = [
            event["status"]
            for event in progress
            if event.get("step_id") == step_id
        ]
        assert statuses == ["starting", "completed"], (step_id, statuses)
    assert all("timestamp" in event for event in events)

    complete = [event for event in events if event.get("type") == "complete"]
    assert len(complete) == 1
    final = complete[0]
    assert final["status"] == "success"
    assert final["pipeline_mode"] == "cached_context"
    assert final["total_results"] == 1
    assert REQUIRED_RECOMMENDATION_KEYS.issubset(
        final["recommendations"][0].keys()
    )


def test_stream_post_accepts_json_booleans(client):
    pipelines.set_llm_override(FakeLLM([selection_response()]))

    response = client.post(
        "/api/recommend_multi_stream",
        json={"query": "BIM", "use_explanation": True, "top_k": 3},
    )

    assert response.status_code == 200
    events = _events(response)
    assert any(event.get("type") == "complete" for event in events)
    assert not any(event.get("type") == "error" for event in events)


def test_stream_post_agentic_mode(client):
    pipelines.set_llm_override(
        FakeLLM(
            [scout_response(in_domain=True, refs=["C01"]), selection_response()]
        )
    )

    response = client.post(
        "/api/recommend_multi_stream",
        json={"query": "digital twins", "mode": "agentic_tree"},
    )

    assert response.status_code == 200
    events = _events(response)
    final = [event for event in events if event.get("type") == "complete"][0]
    assert final["pipeline_mode"] == "agentic_tree"
    assert final["agent_trace"]["short_circuited"] is False


def test_stream_rejects_unknown_mode(client):
    response = client.get(
        "/api/recommend_multi_stream",
        query_string={"query": "BIM", "mode": "nope"},
    )
    assert response.status_code == 400


def test_visualization_endpoint(client):
    response = client.get("/api/visualization_data")
    assert response.status_code == 200
    payload = response.get_json()
    assert isinstance(payload["plot_data"], list)
    assert len(payload["plot_data"]) > 0


def test_spa_deep_links_are_served(client):
    for path in ("/", "/visualization"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.mimetype == "text/html"

    asset = client.get("/vite.svg")
    assert asset.status_code == 200

