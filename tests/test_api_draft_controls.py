"""API-level tests for the draft wait limit and concurrency cap."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app

PAYLOAD = {
    "prompt_token_ids": [5, 12, 7],
    "max_new_tokens": 24,
    "max_positions_per_round": 4,
}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _greedy(client, payload=PAYLOAD):
    resp = client.post(
        "/v1/greedy-decode",
        json={k: payload[k] for k in ("prompt_token_ids", "max_new_tokens")},
    )
    assert resp.status_code == 200
    return resp.json()


def test_fast_draft_rounds_are_ok(client):
    resp = client.post("/v1/speculative-decode", json=PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["rounds"], "expected at least one round"
    assert all(r["draft_status"] == "ok" for r in body["rounds"])
    greedy = _greedy(client)
    assert body["token_ids"] == greedy["token_ids"]
    assert body["stop_reason"] == greedy["stop_reason"]


def test_slow_draft_times_out_and_matches_greedy(client):
    resp = client.post(
        "/v1/speculative-decode",
        json={
            **PAYLOAD,
            "draft_timeout_ms": 10,            # wait at most 10 ms per round
            "simulated_draft_latency_ms": 200,  # draft needs 200 ms -> late
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["rounds"], "expected at least one round"
    assert all(r["draft_status"] == "timeout" for r in body["rounds"])
    assert all(r["drafted_token_ids"] == [] for r in body["rounds"])
    assert all(r["verified_positions"] == 0 for r in body["rounds"])
    assert body["num_draft_model_calls"] == 0
    assert body["num_target_model_calls"] == len(body["rounds"])
    # output identical to the greedy endpoint
    greedy = _greedy(client)
    assert body["token_ids"] == greedy["token_ids"]
    assert body["stop_reason"] == greedy["stop_reason"]


def test_default_timeout_comes_from_env(monkeypatch):
    """With no per-request override, DRAFT_TIMEOUT_MS applies."""
    monkeypatch.setenv("DRAFT_TIMEOUT_MS", "5")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/speculative-decode",
            json={**PAYLOAD, "simulated_draft_latency_ms": 100},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["rounds"]
        assert all(r["draft_status"] == "timeout" for r in body["rounds"])


def test_quota_exhausted_and_recovery_via_api(client):
    """No free draft slot -> quota_exhausted; slot back -> drafting resumes."""
    original = app.state.draft_semaphore
    app.state.draft_semaphore = asyncio.Semaphore(0)  # no slots at all
    try:
        resp = client.post("/v1/speculative-decode", json=PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["rounds"]
        assert all(
            r["draft_status"] == "quota_exhausted" for r in body["rounds"]
        )
        assert body["num_draft_model_calls"] == 0
        greedy = _greedy(client)
        assert body["token_ids"] == greedy["token_ids"]
        assert body["stop_reason"] == greedy["stop_reason"]
    finally:
        app.state.draft_semaphore = original

    # recovery: with the slot pool restored, drafting works again
    resp = client.post("/v1/speculative-decode", json=PAYLOAD)
    assert resp.status_code == 200
    assert all(r["draft_status"] == "ok" for r in resp.json()["rounds"])


@pytest.mark.parametrize(
    "overrides",
    [
        {"draft_timeout_ms": 0},               # must be >= 1
        {"draft_timeout_ms": -5},
        {"draft_timeout_ms": 600_001},         # above the cap
        {"simulated_draft_latency_ms": -1},
        {"simulated_draft_latency_ms": 600_001},
    ],
)
def test_draft_control_validation_errors(client, overrides):
    resp = client.post("/v1/speculative-decode", json={**PAYLOAD, **overrides})
    assert resp.status_code == 422


def test_request_timeout_overrides_env_default(monkeypatch):
    """A generous per-request limit wins over a tiny server default."""
    monkeypatch.setenv("DRAFT_TIMEOUT_MS", "1")  # 1 ms: everything would abort
    with TestClient(app) as client:
        resp = client.post(
            "/v1/speculative-decode",
            json={
                **PAYLOAD,
                "draft_timeout_ms": 5_000,      # per-request override
                "simulated_draft_latency_ms": 20,
            },
        )
        assert resp.status_code == 200
        assert all(
            r["draft_status"] == "ok" for r in resp.json()["rounds"]
        )
