from fastapi.testclient import TestClient

from resume_matcher.main import app

client = TestClient(app)


def test_health() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_match_score_range() -> None:
    r = client.post(
        "/api/v1/match",
        json={
            "resume": "Python developer with FastAPI and Docker experience. "
            "Shipped internal APIs and CI pipelines.",
            "job_description": "Looking for a Python backend engineer. Must know "
            "FastAPI, Docker, and REST API design. Nice to have Kubernetes.",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["relevance_score"] <= 1.0
    assert isinstance(data["matching_keywords"], list)
    assert isinstance(data["missing_keywords"], list)
    assert isinstance(data["suggestions"], list)


def test_rejects_empty_resume() -> None:
    r = client.post(
        "/api/v1/match",
        json={"resume": "   \n  ", "job_description": "Python developer"},
    )
    assert r.status_code == 422
