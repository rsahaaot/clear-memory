"""T05 race / stale cache: old-epoch output never publishes when the fence is on."""
from __future__ import annotations

import asyncio
import threading

import pytest

from app.controller import Conflict
from conftest import OBS_SUPPORT, RecordingGateway, T_PAINT, T_SUPPORT

U = "conv-26"
Q = "Where did Caroline go yesterday?"


def setup(m):
    a = m.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")["source_id"]
    o = m.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    m.add_event(U, "D1:14", 14, T_PAINT, speaker="Melanie")
    return a, o


def test_pause_generation_revoke_resume_fenced(make_mem):
    g = RecordingGateway()
    m = make_mem(llm=g, cache_enabled=False)
    a, o = setup(m)
    fired = []

    def hook(uid):
        if not fired:                      # revoke while the first answer is buffered
            fired.append(1)
            m.revoke(U, [a], "op-race")
    m.after_generate = hook
    r = m.query(U, Q, 4)
    assert r.retries == 1                  # first output discarded
    assert a not in r.evidence_ids and o not in r.evidence_ids
    assert "LGBTQ" not in r.answer
    assert len(g.calls) == 2


def test_unfenced_ablation_publishes_stale_output(make_mem):
    g = RecordingGateway()
    m = make_mem(llm=g, epoch_fence=False, cache_enabled=False)
    a, o = setup(m)
    m.after_generate = lambda uid: m.revoke(U, [a], "op-race") if m.store.states(U, [a])[a] == "ACTIVE" else None
    r = m.query(U, Q, 4)
    assert "LGBTQ" in r.answer             # the race leaks without the fence
    assert r.retries == 0


def test_repeated_fence_failure_raises_conflict(make_mem):
    g = RecordingGateway()
    m = make_mem(llm=g, cache_enabled=False)
    setup(m)
    count = {"n": 0}

    def hook(uid):
        count["n"] += 1
        r = m.add_event(U, f"x{count['n']}", 100 + count["n"], "Painting's a fun way to express my feelings.")
        m.revoke(U, [r["source_id"]], f"op{count['n']}")
    m.after_generate = hook
    with pytest.raises(Conflict):
        m.query(U, Q, 4)


def test_cache_is_epoch_bound(make_mem):
    g = RecordingGateway()
    m = make_mem(llm=g)
    a, o = setup(m)
    r1 = m.query(U, Q, 4)
    assert "LGBTQ" in r1.answer
    assert m.query(U, Q, 4).cached
    m.revoke(U, [a], "op")
    r2 = m.query(U, Q, 4)
    assert not r2.cached and "LGBTQ" not in r2.answer


def test_unfenced_cache_written_during_race_resurrects(make_mem):
    """Ablation A3: an answer cached by an in-flight query after the purge is served later."""
    g = RecordingGateway()
    m = make_mem(llm=g, epoch_fence=False)
    a, o = setup(m)
    m.after_generate = lambda uid: m.revoke(U, [a], "op-race") if m.store.states(U, [a])[a] == "ACTIVE" else None
    m.query(U, Q, 4)
    m.after_generate = None
    r = m.query(U, Q, 4)
    assert r.cached and "LGBTQ" in r.answer


def test_async_query_fenced_against_concurrent_forget(make_mem):
    g = RecordingGateway()
    m = make_mem(llm=g, cache_enabled=False)
    a, o = setup(m)
    gate = threading.Event()

    async def slow_hook(uid):
        if not gate.is_set():
            gate.set()
            await asyncio.to_thread(m.revoke, U, [a], "op-async")
    m.after_generate = slow_hook
    r = asyncio.run(m.aquery(U, Q, 4))
    assert r.retries == 1 and "LGBTQ" not in r.answer


def test_concurrent_threads_never_publish_revoked_evidence(make_mem):
    """Many readers race one writer; every published result is checked against
    the revocation commit order."""
    g = RecordingGateway()
    m = make_mem(llm=g, cache_enabled=False)
    a, o = setup(m)
    published = []
    lock = threading.Lock()

    def reader(i):
        try:
            r = m.query(U, Q, 4)
            with lock:
                published.append((r.epoch, set(r.evidence_ids)))
        except Conflict:
            pass

    ts = [threading.Thread(target=reader, args=(i,)) for i in range(12)]
    for t in ts[:6]:
        t.start()
    rev = m.revoke(U, [a], "op-threads")
    for t in ts[6:]:
        t.start()
    for t in ts:
        t.join()
    for epoch, ids in published:
        if epoch >= rev["epoch"]:
            assert not ids & {a, o}
