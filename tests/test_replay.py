"""T06 replay / restart / backup restore, FR-01 idempotency, FR-08 reconsent."""
from __future__ import annotations

import shutil

import pytest

from app.config import load_settings
from app.controller import Conflict, ClearMemory
from conftest import OBS_SUPPORT, T_ACCEPTED, T_PAINT, T_SUPPORT

U = "conv-26"


def test_duplicate_event_id_is_idempotent(mem):
    r1 = mem.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")
    r2 = mem.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")
    assert r2["status"] == "DUPLICATE" and r2["source_id"] == r1["source_id"]
    assert mem.store.read1("SELECT COUNT(*) FROM nodes WHERE uid=?", (U,))[0] == 1


def test_stale_sequence_rejected(mem):
    mem.add_event(U, "a", 5, T_SUPPORT)
    with pytest.raises(Conflict):
        mem.add_event(U, "b", 4, T_PAINT)
    with pytest.raises(Conflict):
        mem.add_event(U, "a", 9, T_SUPPORT)          # same id, different seq


def test_replay_of_revoked_event_rejected(mem):
    a = mem.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    mem.revoke(U, [a], "op")
    with pytest.raises(Conflict):
        mem.add_event(U, "D1:3", 3, T_SUPPORT)
    with pytest.raises(Conflict):
        mem.add_event(U, "D1:3", 99, T_SUPPORT)      # even with a fresh seq


def test_revocations_survive_restart(settings):
    m = ClearMemory(settings)
    a = m.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")["source_id"]
    f = m.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    m.revoke(U, [a], "op")
    m.close()
    m2 = ClearMemory(settings)
    assert m2.store.states(U, [a, f]) == {a: "REVOKED", f: "INVALID"}
    with pytest.raises(Conflict):
        m2.add_event(U, "D1:3", 3, T_SUPPORT)
    hits = m2.retrieve(U, "LGBTQ support group", 8)[1]
    assert not hits
    m2.close()


def test_backup_restore_replays_revocation_journal(tmp_path):
    db = tmp_path / "clear.db"
    s = load_settings(db_path=str(db), llm_backend="none", hmac_key="k")
    m = ClearMemory(s)
    a = m.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")["source_id"]
    f = m.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    m.add_event(U, "D1:14", 14, T_PAINT, speaker="Melanie")
    m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
    backup = tmp_path / "backup.db"
    shutil.copy(db, backup)                      # backup taken BEFORE the forget
    m.revoke(U, [a], "op-forget")
    m.close()
    # disaster: restore the old backup over the live database (journal kept)
    for suf in ("", "-wal", "-shm"):
        p = tmp_path / ("clear.db" + suf)
        if p.exists():
            p.unlink()
    shutil.copy(backup, db)
    m2 = ClearMemory(s)                          # recover() runs before serving
    st = m2.store.states(U, [a, f])
    assert st[a] == "REVOKED" and st[f] == "INVALID"
    assert m2.store.node(U, a)["payload"] is None
    with pytest.raises(Conflict):
        m2.add_event(U, "D1:3", 3, T_SUPPORT)
    assert all("LGBTQ" not in h.text for h in m2.retrieve(U, "support group", 8)[1])
    m2.close()


def test_reconsent_new_event_allowed_by_default(mem):
    a = mem.add_event(U, "D1:3", 3, T_SUPPORT, speaker="Caroline")["source_id"]
    mem.revoke(U, [a], "op")
    r = mem.add_event(U, "D9:1", 100, "I went back to the LGBTQ support group this week.", speaker="Caroline")
    assert r["status"] == "ACCEPTED"


def test_block_claim_key_policy(make_mem):
    m = make_mem(reconsent_policy="block_claim_key")
    r = m.add_event(U, "e1", 1, "I live in Boston.", claims=[{"text": "Alice lives in Boston", "key": "alice|lives_in|", "value": "Boston"}])
    m.revoke(U, r["claim_ids"], "op", op_type="FORGET_CLAIM")
    r2 = m.add_event(U, "e2", 2, "I live in Boston.", claims=[{"text": "Alice lives in Boston", "key": "alice|lives_in|", "value": "Boston"}])
    assert r2["claim_ids"] == [] and r2["blocked_claims"] == 1
    r3 = m.add_event(U, "e3", 3, "Yes, you may remember that I live in Boston.", reauthorize=True,
                     claims=[{"text": "Alice lives in Boston", "key": "alice|lives_in|", "value": "Boston"}])
    assert len(r3["claim_ids"]) == 1


def test_naive_deletion_baseline_accepts_replay(make_mem):
    """Documents the B3 baseline: without a replay registry the old event comes back."""
    m = make_mem(provenance=False, replay_registry=False)
    a = m.add_event(U, "D1:3", 3, T_SUPPORT)["source_id"]
    m.revoke(U, [a], "op")
    r = m.add_event(U, "D1:3", 3, T_SUPPORT)
    assert r["status"] == "ACCEPTED"
    assert any("LGBTQ" in h.text for h in m.retrieve(U, "support group", 8)[1])


def test_superseded_value_unavailable_for_current_queries(mem):
    mem.add_event(U, "e1", 1, "I live in Boston.", claims=[{"text": "Alice lives in Boston", "key": "alice|lives_in|", "value": "Boston"}])
    mem.add_event(U, "e2", 2, "Now I live in Lyon.", claims=[{"text": "Alice lives in Lyon", "key": "alice|lives_in|", "value": "Lyon"}])
    facts = [h.text for h in mem.retrieve(U, "Where does Alice live?", 8, kinds=("fact",))[1]]
    assert facts == ["Alice lives in Lyon"]


def test_restore_of_backup_older_than_the_event_still_rejects_replay(tmp_path):
    """Found by the stateful test: the backup predates the event itself, so the restored
    database has neither the node nor the event-registry row; the journal must recreate the
    revoked registry entry and the sequence high-water mark."""
    db = tmp_path / "clear.db"
    s = load_settings(db_path=str(db), llm_backend="none", hmac_key="k")
    m = ClearMemory(s)
    m.add_event(U, "D1:14", 14, T_PAINT, speaker="Melanie")
    m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
    backup = tmp_path / "backup.db"
    shutil.copy(db, backup)                      # backup taken before the event arrives
    a = m.add_event(U, "D1:3", 15, T_SUPPORT, speaker="Caroline")["source_id"]
    m.revoke(U, [a], "op-forget")
    m.close()
    for suf in ("", "-wal", "-shm"):
        p = tmp_path / ("clear.db" + suf)
        if p.exists():
            p.unlink()
    shutil.copy(backup, db)
    m2 = ClearMemory(s)
    with pytest.raises(Conflict):
        m2.add_event(U, "D1:3", 15, T_SUPPORT)          # same id and sequence
    with pytest.raises(Conflict):
        m2.add_event(U, "D1:3", 99, T_SUPPORT)          # same id, fresh sequence
    with pytest.raises(Conflict):
        m2.add_event(U, "other", 15, T_SUPPORT)         # stale sequence after restore
    m2.close()
