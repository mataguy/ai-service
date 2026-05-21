"""Базовые тесты AI-сервиса."""

import pytest
from fastapi.testclient import TestClient
from ai_service.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_playlist_happy():
    resp = client.post("/playlist", json={"mood": "happy", "limit": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["mood"] == "happy"
    assert "tracks" in data


def test_playlist_unknown_mood():
    resp = client.post("/playlist", json={"mood": "unknown_mood", "limit": 5})
    # Неизвестное настроение → fallback на calm, всё равно 200
    assert resp.status_code == 200


def test_mood_text():
    resp = client.post("/mood", json={"text": "музыка для утренней пробежки", "limit": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert "tracks" in data
    assert data["query"] == "музыка для утренней пробежки"


def test_analyze_wrong_format():
    resp = client.post(
        "/analyze",
        files={"file": ("test.txt", b"not audio", "text/plain")},
    )
    assert resp.status_code == 400
