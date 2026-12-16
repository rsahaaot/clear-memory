"""HTTP contract tests (FastAPI TestClient / HTTPX)."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.controller import ClearMemory
from app.main import create_app
from conftest import OBS_SUPPORT, RecordingGateway, SUMMARY, T_PAINT, T_SUPPORT

TA, TB, TADMIN = "tok-alice-123456", "tok-bob-1234567", "tok-admin-12345"


@pytest.fixture
def client(tmp_path):
    s = load_settings(db_path=str(tmp_path / "api.db"), llm_backend="none", hmac_key="k",
                      tokens={TA: "alice", TB: "bob", TADMIN: "admin"}, admin_tokens=[TADMIN])
    m = ClearMemory(s, llm=RecordingGateway())
    app = create_app(s, memory=m)
    with TestClient(app) as c:
        c.memory = m
        yield c
    m.close()


H = lambda t: {"Authorization": f"Bearer {t}"}


def test_auth_required(client):
    assert client.post("/v1/events", json={"text": "x"}).status_code == 401
    assert client.post("/v1/events", json={"text": "x"}, headers=H("wrong")).status_code == 401


def test_validation_422(client):
    assert client.post("/v1/events", json={"text": ""}, headers=H(TA)).status_code == 422
    assert client.post("/v1/query", json={"query": "x", "top_k": 99}, headers=H(TA)).status_code == 422
    assert client.post("/v1/forget/resolve", json={"scope_type": "nope", "selector": "x"}, headers=H(TA)).status_code == 422


def test_full_flow(client):
    r = client.post("/v1/events", json={"event_id": "D1:3", "seq": 3, "text": T_SUPPORT, "speaker": "Caroline",
                                        "scope": "S1"}, headers=H(TA))
    assert r.status_code == 200 and r.json()["status"] == "ACCEPTED"
    sid = r.json()["source_id"]
    r = client.post("/v1/events", json={"event_id": "D1:14", "seq": 14, "text": T_PAINT, "speaker": "Melanie"},
                    headers=H(TA))
    # stale sequence
    assert client.post("/v1/events", json={"event_id": "old", "seq": 1, "text": T_PAINT}, headers=H(TA)).status_code == 409
    q = client.post("/v1/query", json={"query": "Where did Caroline go?", "top_k": 4}, headers=H(TA)).json()
    assert sid in q["evidence_ids"] and "LGBTQ" in q["answer"]
    res = client.post("/v1/forget/resolve", json={"scope_type": "event", "selector": "D1:3"}, headers=H(TA)).json()
    assert res["targets"] == [sid] and res["confirmation_token"]
    f = client.post("/v1/forget", json={"operation_id": "op-1", "confirmation_token": res["confirmation_token"]},
                    headers=H(TA))
    assert f.status_code == 200 and f.json()["logical_status"] == "LOGICALLY_REVOKED"
    # stale token reuse with a new operation id -> 409
    f2 = client.post("/v1/forget", json={"operation_id": "op-2", "confirmation_token": res["confirmation_token"]},
                     headers=H(TA))
    assert f2.status_code == 409
    q2 = client.post("/v1/query", json={"query": "Where did Caroline go?", "top_k": 4}, headers=H(TA)).json()
    assert sid not in q2["evidence_ids"] and "LGBTQ" not in (q2["answer"] or "")
    for _ in range(50):
        op = client.get("/v1/operations/op-1", headers=H(TA)).json()
        if op["purge_status"] == "COMPLETE":
            break
        time.sleep(0.05)
    assert op["purge_status"] == "COMPLETE"
    assert "LGBTQ" not in str(op)
    # replay rejected
    assert client.post("/v1/events", json={"event_id": "D1:3", "seq": 3, "text": T_SUPPORT}, headers=H(TA)).status_code == 409
    mem = client.get("/v1/memory", headers=H(TA)).json()
    assert all(n["text"] is None for n in mem if n["state"] in ("REVOKED", "INVALID"))


def test_uid_comes_from_token_not_body(client):
    client.post("/v1/events", json={"event_id": "e1", "seq": 1, "text": T_SUPPORT, "uid": "bob"}, headers=H(TA))
    assert client.get("/v1/memory", headers=H(TB)).json() == []
    assert len(client.get("/v1/memory", headers=H(TA)).json()) == 1


def test_other_user_operation_not_visible(client):
    client.post("/v1/events", json={"event_id": "e1", "seq": 1, "text": T_SUPPORT}, headers=H(TA))
    res = client.post("/v1/forget/resolve", json={"scope_type": "event", "selector": "e1"}, headers=H(TA)).json()
    client.post("/v1/forget", json={"operation_id": "op-a", "confirmation_token": res["confirmation_token"]}, headers=H(TA))
    assert client.get("/v1/operations/op-a", headers=H(TB)).status_code == 404
    bad = client.post("/v1/forget", json={"operation_id": "op-b", "confirmation_token": res["confirmation_token"]}, headers=H(TB))
    assert bad.status_code in (400, 403, 409)


def test_compact_admin_only(client):
    client.post("/v1/events", json={"text": T_SUPPORT}, headers=H(TA))
    assert client.post("/v1/memory/compact", json={"budget_bytes": 10}, headers=H(TA)).status_code == 403
    r = client.post("/v1/memory/compact", json={"budget_bytes": 10, "uid": "alice"}, headers=H(TADMIN))
    assert r.status_code == 200 and r.json()["evicted"] == 1


def test_console_and_health(client):
    assert client.get("/").status_code == 200 and "CLEAR" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/openapi.json").status_code == 200


def test_503_when_llm_unavailable(tmp_path):
    from app.llm import OllamaGateway
    s = load_settings(db_path=str(tmp_path / "x.db"), hmac_key="k", tokens={TA: "alice"})
    m = ClearMemory(s, llm=OllamaGateway("http://127.0.0.1:9", "qwen2.5:3b", timeout=2))
    with TestClient(create_app(s, memory=m)) as c:
        c.post("/v1/events", json={"text": T_SUPPORT}, headers=H(TA))
        r = c.post("/v1/query", json={"query": "support group?"}, headers=H(TA))
        assert r.status_code == 503
        r = c.post("/v1/query", json={"query": "support group?", "generate": False}, headers=H(TA))
        assert r.status_code == 200 and r.json()["answer"] is None
    m.close()
