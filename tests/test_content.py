"""Content-level revocation: merged expressions, pending/failed cleanup, multi-level chains.

Texts are verbatim LoCoMo conv-26 turns (D1:9, D5:3) and the observations LoCoMo
releases for them.
"""
from __future__ import annotations

import pytest

from app import provenance as prov

U = "conv-26"
D19 = "Gonna continue my edu and check out career options, which is pretty exciting!"
D53 = "It made me want to use my story to help others too, maybe through counseling."
O_EDU = "Caroline is planning to continue her education and explore career options in counseling or mental health."
O_CAR = "Caroline is considering a career in counseling and mental health to help others."
Q = "Is Caroline going to continue her education?"


def setup(m, chain_depth=2):
    a = m.add_event(U, "D1:9", 9, D19, speaker="Caroline", scope="S1")["source_id"]
    b = m.add_event(U, "D5:3", 53, D53, speaker="Caroline", scope="S5")["source_id"]
    f1 = m.add_derived(U, "fact", O_EDU, [[a]], subject="Caroline", scope="S1")
    f2 = m.add_derived(U, "fact", O_CAR, [[b]], subject="Caroline", scope="S1")
    assert f1 == f2, "the two observations must merge at the test threshold"
    chain = [f1]
    s = m.add_derived(U, "summary", "Session 1: " + O_EDU, [[f1]], scope="S1")
    chain.append(s)
    for d in range(chain_depth - 1):
        s = m.add_derived(U, "summary", f"Level {d + 2} digest: " + O_EDU, [[s]], scope=f"L{d + 2}")
        chain.append(s)
    return a, b, f1, chain


def texts(m):
    return " ".join(h.text for h in m.retrieve(U, Q, 16)[1])


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_withdrawn_expression_never_served_while_cleanup_pending(make_mem, depth):
    m = make_mem(alias_threshold=0.80, fail_cleanup=True)
    a, b, f1, chain = setup(m, depth)
    r = m.revoke(U, [a], "op")
    assert r["purge_status"] == "PENDING"
    assert "continue her education" not in texts(m)             # immediately after commit
    n = m.store.node(U, f1)
    assert n["state"] == "ACTIVE" and n["payload"] == O_CAR      # re-pointed inside the transaction
    for s in chain[1:]:
        assert m.store.states(U, [s])[s] == "INVALID"            # consumers of the withdrawn wording
        assert m.store.node(U, s)["payload"] is None
    with m.store.tx() as c:
        assert prov.check_content_invariant(c, U) == []


def test_cleanup_failure_then_retry(make_mem):
    m = make_mem(alias_threshold=0.80, fail_cleanup=True)
    a, b, f1, chain = setup(m, 2)
    m.revoke(U, [a], "op")
    for _ in range(3):                                           # failures do not expose anything
        with pytest.raises(RuntimeError):
            m.cleanup(U, "op")
        assert "continue her education" not in texts(m)
    m.s.fail_cleanup = False
    m.retry_pending(U)
    assert m.operation(U, "op")["purge_status"] == "COMPLETE"
    assert "continue her education" not in texts(m)
    assert "considering a career in counseling" in texts(m)      # rebuilt summary uses surviving wording
    with m.store.tx() as c:
        assert prov.check_content_invariant(c, U) == []


def test_deferred_design_exposes_withdrawn_expression(make_mem):
    """Ablation: content changes deferred to cleanup, no propagation, no retrieval guard."""
    m = make_mem(alias_threshold=0.80, fail_cleanup=True, atomic_content=False, expr_propagation=False,
                 expr_guard=False)
    a, b, f1, chain = setup(m, 2)
    m.revoke(U, [a], "op")
    assert "continue her education" in texts(m)                  # exposed while cleanup is pending
    m.s.fail_cleanup = False
    m.retry_pending(U)
    assert "continue her education" in texts(m)                  # the summary chain keeps it forever
    with m.store.tx() as c:
        assert prov.check_content_invariant(c, U, require_denied_cleared=False) != []


def test_revoking_the_other_restatement_keeps_original_wording(make_mem):
    m = make_mem(alias_threshold=0.80)
    a, b, f1, chain = setup(m, 2)
    m.revoke(U, [b], "op")
    assert m.store.node(U, f1)["payload"] == O_EDU
    assert all(m.store.states(U, [s])[s] == "ACTIVE" for s in chain)   # consumed wording still alive


def test_both_restatements_revoked_denies_everything(make_mem):
    m = make_mem(alias_threshold=0.80)
    a, b, f1, chain = setup(m, 3)
    m.revoke(U, [a, b], "op")
    assert set(m.store.states(U, [f1, *chain]).values()) == {"INVALID"}
    assert "counseling" not in texts(m)


def test_new_child_cannot_pin_withdrawn_expression(make_mem):
    m = make_mem(alias_threshold=0.80)
    a, b, f1, chain = setup(m, 1)
    m.revoke(U, [a], "op")
    s = m.add_derived(U, "summary", "Caroline wants to work in counseling.", [[f1]], scope="S9")
    row = m.store.read1("SELECT parent_expr FROM supports WHERE uid=? AND child=?", (U, s))
    assert row[0] == m.store.node(U, f1)["expr_group"] != 0      # pinned to the surviving wording


def test_journal_replay_restores_content_level_state(tmp_path):
    import shutil
    from app.config import load_settings
    from app.controller import ClearMemory
    s = load_settings(db_path=str(tmp_path / "p.db"), llm_backend="none", hmac_key="k", alias_threshold=0.80)
    m = ClearMemory(s)
    a, b, f1, chain = setup(m, 2)
    m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copy(tmp_path / "p.db", tmp_path / "backup.db")
    m.revoke(U, [a], "op")
    m.close()
    for suf in ("", "-wal", "-shm"):
        (tmp_path / ("p.db" + suf)).unlink(missing_ok=True)
    shutil.copy(tmp_path / "backup.db", tmp_path / "p.db")
    m2 = ClearMemory(s)
    assert m2.store.node(U, f1)["payload"] == O_CAR
    assert all(m2.store.states(U, [x])[x] == "INVALID" for x in chain[1:])
    assert "continue her education" not in " ".join(h.text for h in m2.retrieve(U, Q, 16)[1])
    with m2.store.tx() as c:
        assert prov.check_content_invariant(c, U) == []
    m2.close()
