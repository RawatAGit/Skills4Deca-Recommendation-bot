"""Flask REST contract tests (mocked DeepSeek, no network)."""

from __future__ import annotations

import pytest

import app as app_module
from backend import advisor
from conftest import FakeLLM, recommend_response

REQUIRED_RECOMMENDATION_KEYS = {
    "course_id",
    "course_title",
    "university",
    "university_short",
    "course_summary",
    "relevance_score",
    "reason",
    "matched_concepts",
}


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "healthy"
    assert payload["provider"] == "deepseek"
    assert payload["course_metadata_loaded"] == 49
    assert payload["model"]


def test_recommend_requires_query(client):
    response = client.post("/api/recommend", json={"query": "   "})
    assert response.status_code == 400
    assert response.get_json()["error"] == "Query parameter is required."


def test_recommend_rejects_overlong_query(client):
    response = client.post("/api/recommend", json={"query": "x" * 501})
    assert response.status_code == 400


def test_recommend_returns_recommendations_and_related(client):
    advisor.set_llm_override(FakeLLM([recommend_response(related=["C02"])]))

    response = client.post(
        "/api/recommend", json={"query": "solar energy systems", "top_k": 5}
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["total_results"] == 1
    assert payload["usage"]["total_llm_calls"] == 1
    assert REQUIRED_RECOMMENDATION_KEYS.issubset(payload["recommendations"][0].keys())
    assert len(payload["related_courses"]) == 1
    assert {"course_id", "course_title", "reason"}.issubset(
        payload["related_courses"][0].keys()
    )


def test_recommend_maps_llm_failure_to_502(client):
    advisor.set_llm_override(FakeLLM(["not json", "still not json"]))

    response = client.post("/api/recommend", json={"query": "BIM"})

    assert response.status_code == 502
    assert "temporarily unavailable" in response.get_json()["error"]


def test_legacy_endpoints_are_gone(client):
    assert client.post("/api/recommend_multi", json={"query": "BIM"}).status_code in (404, 405)
    assert client.get("/api/recommend_multi_stream?query=BIM").status_code == 404


def test_chat_returns_reply(client):
    advisor.set_llm_override(FakeLLM(["Take the BIM course first."]))

    response = client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Which first?"}],
            "query": "BIM",
            "recommended_ids": ["Nr. 7_MS6-Pikas BIM"],
        },
    )

    assert response.status_code == 200
    assert response.get_json()["reply"] == "Take the BIM course first."


def test_chat_requires_user_message(client):
    response = client.post("/api/chat", json={"messages": []})
    assert response.status_code == 400


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setattr(app_module, "_rate_limiter", app_module._RateLimiter())
    advisor.set_llm_override(FakeLLM([recommend_response()]))
    headers = {"X-Forwarded-For": "203.0.113.7"}

    first = client.post("/api/recommend", json={"query": "BIM"}, headers=headers)
    second = client.post("/api/recommend", json={"query": "BIM"}, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429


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

