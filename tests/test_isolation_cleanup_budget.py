"""T07 isolation / ambiguity, T08 cleanup failure, T09 budget / update, store contracts."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.controller import Ambiguous, Conflict, ClearError, ClearMemory
from app.embed import from_blob, normalise, to_blob
from app.policy import NodeStat, Weights, frequency, recency, select_evictions, utility
from conftest import OBS_PAINT, OBS_SUPPORT, T_ACCEPTED, T_KIDS, T_PAINT, T_STORIES, T_SUPPORT

U = "conv-26"


# ---------------------------------------------------------------- T07
def test_tenant_isolation_with_identical_ids_and_text(mem):
    ra = mem.add_event("alice", "D1:3", 3, T_SUPPORT, speaker="Caroline", source_id="same-id")
    rb = mem.add_event("bob", "D1:3", 3, T_SUPPORT, speaker="Caroline", source_id="same-id")
    mem.revoke("alice", ["same-id"], "op")
    assert mem.store.states("alice", ["same-id"])["same-id"] == "REVOKED"
    assert mem.store.states("bob", ["same-id"])["same-id"] == "ACTIVE"
    assert any("LGBTQ" in h.text for h in mem.retrieve("bob", "support group", 4)[1])
    assert not mem.retrieve("alice", "support group", 4)[1]
    # alice cannot target bob's nodes by id
    with pytest.raises(ClearError):
        mem.revoke("alice", ["bob-only"], "op2")


def test_confirmation_token_bound_to_user_and_epoch(mem):
    mem.add_event("alice", "e1", 1, T_SUPPORT)
    mem.add_event("bob", "e1", 1, T_SUPPORT)
    r = mem.resolve("alice", "event", "e1")
    with pytest.raises(ClearError):
        mem.forget("bob", "op", r["confirmation_token"])            # wrong user
    a2 = mem.add_event("alice", "e2", 2, T_PAINT)["source_id"]
    mem.revoke("alice", [a2], "bump")                                # epoch moves on
    with pytest.raises(Conflict):
        mem.forget("alice", "op", r["confirmation_token"])           # stale token -> 409
    tampered = r["confirmation_token"][:-3] + "abc"
    with pytest.raises(ClearError):
        mem.forget("alice", "op3", tampered)


def test_ambiguous_text_forget_requires_confirmation(mem):
    mem.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")
    mem.add_event(U, "D1:5", 5, T_STORIES, speaker="Caroline")
    mem.add_event(U, "D1:7", 7, T_ACCEPTED, speaker="Caroline")
    r = mem.resolve(U, "text", "the support group")
    assert r["ambiguous"] is True and r["confirmation_token"] is None and len(r["candidates"]) >= 2
    e0 = mem.epoch(U)
    pick = r["candidates"][0]["id"]
    r2 = mem.resolve(U, "node", pick)
    assert r2["targets"] == [pick] and r2["confirmation_token"]
    assert mem.epoch(U) == e0


# ---------------------------------------------------------------- T08
def test_cleanup_failure_keeps_logical_denial_and_retry_succeeds(make_mem):
    m = make_mem(fail_cleanup=True)
    a = m.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    f = m.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    res = m.revoke(U, [a], "op-fail")
    assert res["logical_status"] == "LOGICALLY_REVOKED" and res["purge_status"] == "PENDING"
    assert not m.retrieve(U, "LGBTQ support group", 8)[1]           # denied before purge
    assert m.operation(U, "op-fail")["purge_status"] == "PENDING"
    m.s.fail_cleanup = False
    out = m.retry_pending(U)
    assert out and out[0]["purge_status"] == "COMPLETE"
    assert m.store.node(U, a)["payload"] is None and m.store.node(U, f)["vector"] is None
    op = m.operation(U, "op-fail")
    assert op["purge_status"] == "COMPLETE" and op["jobs_complete"] == op["jobs_total"] == 2


def test_audit_output_is_content_free(mem):
    a = mem.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    mem.revoke(U, [a], "op")
    op = mem.operation(U, "op")
    flat = repr(op)
    assert "LGBTQ" not in flat and "support" not in flat
    for n in mem.list_nodes(U):
        if n["state"] in ("REVOKED", "INVALID"):
            assert n["text"] is None
    rows = mem.store.read("SELECT * FROM revocations WHERE uid=?", (U,))
    assert rows and all("LGBTQ" not in repr(tuple(r)) for r in rows)


def test_purged_text_absent_from_database_file(tmp_path, make_mem):
    m = make_mem("phys.db")
    canary_turn = T_SUPPORT
    a = m.add_event(U, "D1:3", 3, canary_turn)["source_id"]
    m.add_event(U, "D1:14", 14, T_PAINT)
    m.revoke(U, [a], "op")
    m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
    m.store.conn.execute("VACUUM")
    data = b""
    for suf in ("", "-wal"):
        p = Path(m.s.db_path + suf)
        if p.exists():
            data += p.read_bytes()
    assert b"LGBTQ support group yesterday" not in data
    assert b"lake sunrise" in data                 # retained text is still stored


# ---------------------------------------------------------------- T09
def test_budget_eviction_keeps_pinned_and_reports_infeasible(mem):
    ids = []
    for i, t in enumerate([T_SUPPORT, T_STORIES, T_ACCEPTED, T_PAINT, T_KIDS]):
        ids.append(mem.add_event(U, f"e{i}", i, t)["source_id"])
    with mem.store.tx() as c:
        c.execute("UPDATE nodes SET pinned=1 WHERE uid=? AND id=?", (U, ids[3]))
    total = mem.store.active_bytes(U, mem.s.metadata_bytes)
    r = mem.compact(U, budget=total // 2)
    assert r["feasible"] and r["active_bytes_after"] <= total // 2
    assert mem.store.states(U, [ids[3]])[ids[3]] == "ACTIVE"
    ev = mem.store.read("SELECT * FROM evictions WHERE uid=?", (U,))
    assert len(ev) == r["evicted"] and all("LGBTQ" not in repr(tuple(x)) for x in ev)
    r2 = mem.compact(U, budget=1)
    assert r2["feasible"] is False                  # only the pinned node is left
    assert mem.store.states(U, [ids[3]])[ids[3]] == "ACTIVE"


def test_eviction_is_not_revocation(mem):
    a = mem.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    f = mem.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    with mem.store.tx() as c:
        c.execute("UPDATE nodes SET pinned=1 WHERE uid=? AND id=?", (U, f))
    mem.compact(U, budget=mem.store.node(U, f)["nbytes"] + mem.s.metadata_bytes)
    assert mem.store.states(U, [a, f]) == {a: "EVICTED", f: "ACTIVE"}   # evicted parent still supports
    r = mem.add_event(U, "D1:3b", 30, T_SUPPORT)                        # may be relearned
    assert r["status"] == "ACCEPTED"


def test_utility_formula_values():
    w = Weights()
    n = NodeStat("x", 100, created=0.0, accessed=None, hits=20, importance=1.0, pinned=False,
                 dependents=10, vector=None)
    u = utility(n, now=0.0, w=w, redundancy=0.0)
    assert u == pytest.approx(0.25 + 0.20 + 0.35 + 0.20)
    n2 = NodeStat("y", 100, created=0.0, accessed=None, hits=0, importance=0.0, pinned=False,
                  dependents=0, vector=None)
    assert utility(n2, now=30 * 86400, w=w, redundancy=1.0) == pytest.approx(0.25 * np.exp(-1) - 0.15)
    assert recency(0, 30) == 1.0 and frequency(0, 20) == 0.0 and frequency(400, 20) == 1.0


def test_policies_order():
    mk = lambda i, created, accessed: NodeStat(str(i), 100, created, accessed, 0, 0.5, False, 0, None)
    nodes = [mk(0, 10.0, 50.0), mk(1, 20.0, None), mk(2, 5.0, 60.0)]
    assert select_evictions(nodes, 100, 100.0, "fifo").evicted == ["2", "0"]
    assert select_evictions(nodes, 100, 100.0, "lru").evicted == ["1", "0"]


# ---------------------------------------------------------------- store contracts
def test_vector_blob_contract():
    v = normalise(np.arange(384, dtype=np.float32))
    b = to_blob(v)
    assert len(b) == 1536
    assert np.allclose(from_blob(b), v)
    z = normalise(np.zeros(384, dtype=np.float32))
    assert not np.isnan(z).any()
    with pytest.raises(ValueError):
        to_blob(np.zeros(10))
    with pytest.raises(ValueError):
        from_blob(b"\x00" * 100)


def test_foreign_keys_and_rollback(mem):
    with pytest.raises(sqlite3.IntegrityError):
        with mem.store.tx() as c:
            c.execute("INSERT INTO supports(uid, child, group_id, parent) VALUES ('u','a',0,'b')")
    mem.add_event(U, "e1", 1, T_SUPPORT)
    with pytest.raises(RuntimeError):
        with mem.store.tx() as c:
            c.execute("UPDATE users SET epoch=99 WHERE uid=?", (U,))
            raise RuntimeError("fault after write, before commit")
    assert mem.epoch(U) == 0


def test_fault_inside_revocation_rolls_back(mem, monkeypatch):
    a = mem.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    f = mem.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    import app.controller as ctl

    def boom(*a, **k):
        raise RuntimeError("crash mid-transaction")
    monkeypatch.setattr(ctl.ClearMemory, "_purge_cache", boom)
    with pytest.raises(RuntimeError):
        mem.revoke(U, [a], "op")
    assert mem.epoch(U) == 0
    assert mem.store.states(U, [a, f]) == {a: "ACTIVE", f: "ACTIVE"}
    assert mem.operation(U, "op", missing_ok=True) is None


def test_store_failure_fails_closed(mem):
    from app.controller import Invalid
    mem.add_event(U, "e1", 1, T_SUPPORT)
    mem.store.conn.close()
    with pytest.raises(Exception):
        mem.retrieve(U, "support group", 4)


def test_query_input_validation(mem):
    from app.controller import Invalid
    with pytest.raises(Invalid):
        mem.retrieve(U, "x", top_k=0)
    with pytest.raises(Invalid):
        mem.retrieve(U, "x", top_k=999)
    with pytest.raises(Invalid):
        mem.add_event(U, "e", 1, "   ")
