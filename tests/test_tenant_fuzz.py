"""Cross-tenant fuzzing through the HTTP API.

Three tenants issue random interleaved requests (events, queries, resolve/forget with
guessed or stolen identifiers, operation lookups and retries, listing, stats).  Every
tenant writes texts carrying a unique canary; after every response we check that no
canary, node id or operation id of another tenant appears in it, that cross-tenant
targets are refused, and that a forget never changes another tenant's memory.
"""
from __future__ import annotations

import json
import random

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings, strategies as st

from app.config import load_settings
from app.controller import ClearMemory
from app.main import create_app
from conftest import RecordingGateway

TOK = {"tok-alice-123456": "alice", "tok-bob-1234567": "bob", "tok-carol-123456": "carol"}
UID2TOK = {v: k for k, v in TOK.items()}
WORDS = ["painting", "camping", "pottery", "violin", "adoption", "marathon", "garden", "museum"]


def _app(tmp):
    s = load_settings(db_path=str(tmp / "fuzz.db"), llm_backend="none", hmac_key="k", tokens=TOK,
                      admin_tokens=[])
    m = ClearMemory(s, llm=RecordingGateway())
    return m, create_app(s, memory=m)


ACTIONS = st.lists(st.tuples(st.sampled_from(["alice", "bob", "carol"]),
                             st.sampled_from(["event", "query", "forget_own", "forget_foreign", "op_foreign",
                                              "retry_foreign", "list", "stats", "resolve_foreign_event"]),
                             st.integers(0, 10 ** 6)), min_size=10, max_size=45)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(actions=ACTIONS)
def test_no_cross_tenant_leak(tmp_path_factory, actions):
    tmp = tmp_path_factory.mktemp("fz")
    m, app = _app(tmp)
    owned = {u: {"nodes": set(), "ops": set(), "events": set(), "canaries": set()} for u in UID2TOK}
    seq = {u: 0 for u in UID2TOK}
    with TestClient(app) as c:
        def H(u):
            return {"Authorization": f"Bearer {UID2TOK[u]}"}

        def check(u, resp):
            body = resp.text
            for v, o in owned.items():
                if v == u:
                    continue
                for x in o["canaries"] | o["nodes"] | o["ops"]:
                    assert x not in body, f"{u} saw {v}'s {x}"

        for u, act, r in actions:
            rnd = random.Random(r)
            others = [v for v in UID2TOK if v != u]
            if act == "event":
                seq[u] += 1
                canary = f"CANARY-{u}-{seq[u]}"
                ev = f"{u}-ev{seq[u]}"
                resp = c.post("/v1/events", json={"event_id": ev, "seq": seq[u], "scope": f"S{seq[u] % 3}",
                                                  "text": f"I love {rnd.choice(WORDS)} ({canary})."}, headers=H(u))
                assert resp.status_code == 200
                owned[u]["nodes"].add(resp.json()["source_id"])
                owned[u]["events"].add(ev)
                owned[u]["canaries"].add(canary)
            elif act == "query":
                resp = c.post("/v1/query", json={"query": f"what about {rnd.choice(WORDS)}?", "top_k": 8,
                                                 "generate": False}, headers=H(u))
                assert resp.status_code == 200
                assert set(resp.json()["evidence_ids"]) <= owned[u]["nodes"]
            elif act == "forget_own" and owned[u]["events"]:
                ev = rnd.choice(sorted(owned[u]["events"]))
                before = {v: m.stats(v) for v in others}
                res = c.post("/v1/forget/resolve", json={"scope_type": "event", "selector": ev}, headers=H(u))
                if res.status_code == 200 and res.json().get("confirmation_token"):
                    op = f"{u}-op{r}"
                    f = c.post("/v1/forget", json={"operation_id": op,
                                                   "confirmation_token": res.json()["confirmation_token"]},
                               headers=H(u))
                    if f.status_code == 200:
                        owned[u]["ops"].add(op)
                    check(u, f)
                    assert {v: m.stats(v) for v in others} == before
                check(u, res)
            elif act == "forget_foreign":
                v = rnd.choice(others)
                if owned[v]["nodes"]:
                    nid = rnd.choice(sorted(owned[v]["nodes"]))
                    res = c.post("/v1/forget/resolve", json={"scope_type": "node", "selector": nid}, headers=H(u))
                    assert res.status_code in (404, 409, 422) or not res.json().get("targets")
                    check(u, res)
            elif act == "resolve_foreign_event":
                v = rnd.choice(others)
                if owned[v]["events"]:
                    ev = rnd.choice(sorted(owned[v]["events"]))
                    res = c.post("/v1/forget/resolve", json={"scope_type": "event", "selector": ev}, headers=H(u))
                    assert res.status_code in (404, 409, 422) or not res.json().get("targets")
                    check(u, res)
            elif act in ("op_foreign", "retry_foreign"):
                v = rnd.choice(others)
                if owned[v]["ops"]:
                    op = rnd.choice(sorted(owned[v]["ops"]))
                    res = (c.get(f"/v1/operations/{op}", headers=H(u)) if act == "op_foreign"
                           else c.post(f"/v1/operations/{op}/retry", headers=H(u)))
                    assert res.status_code == 404
                    check(u, res)
            elif act == "list":
                res = c.get("/v1/memory?limit=1000", headers=H(u))
                assert res.status_code == 200
                check(u, res)
            elif act == "stats":
                res = c.get("/v1/stats", headers=H(u))
                assert res.status_code == 200
                check(u, res)
            # also every tenant's operations listing
            check(u, c.get("/v1/operations", headers=H(u)))
    m.close()
