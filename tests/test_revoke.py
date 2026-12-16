"""T01 direct/paraphrase, T02 chain, T03 alternative support, T04 mixed summary, FORGET_CLAIM."""
from __future__ import annotations

import pytest

from app.controller import FORGET_CLAIM, Invalid, NotFound
from conftest import (OBS_PAINT, OBS_SUPPORT, SUMMARY, T_ACCEPTED, T_KIDS, T_PAINT, T_STORIES,
                      T_SUPPORT)

U = "conv-26"


def ingest_session(m, uid=U):
    a = m.add_event(uid, "D1:3", 3, T_SUPPORT, speaker="Caroline", scope="S1")["source_id"]
    b = m.add_event(uid, "D1:5", 5, T_STORIES, speaker="Caroline", scope="S1")["source_id"]
    c = m.add_event(uid, "D1:14", 14, T_PAINT, speaker="Melanie", scope="S1")["source_id"]
    o1 = m.add_derived(uid, "fact", OBS_SUPPORT, [[a, b]], scope="S1")
    o2 = m.add_derived(uid, "fact", OBS_PAINT, [[c]], scope="S1")
    s = m.add_derived(uid, "summary", SUMMARY, [[o1, o2]], scope="S1")
    return a, b, c, o1, o2, s


def all_text(m, uid, q, k=32):
    return " ".join(h.text for h in m.retrieve(uid, q, k)[1])


def test_t01_direct_and_paraphrase_absent_after_forget(mem):
    a, b, c, o1, o2, s = ingest_session(mem)
    assert "support group" in all_text(mem, U, "When did Caroline go to the LGBTQ support group?")
    r = mem.resolve(U, "event", ["D1:3"])
    mem.forget(U, "op-t01", r["confirmation_token"])
    for q in ["When did Caroline go to the LGBTQ support group?",            # direct
              "Has Caroline been to any meetings for transgender people?",   # paraphrase
              "What did Caroline do yesterday?"]:
        _, hits = mem.retrieve(U, q, 32)
        ids = {h.id for h in hits}
        assert not ids & {a, o1}, "forbidden evidence id retrieved"
        assert all("LGBTQ" not in h.text for h in hits)
    # the painting fact is unrelated and must stay
    assert "lake sunrise" in all_text(mem, U, "What did Melanie paint?")


def test_t02_chain_invalidates_all_unsupported_descendants(mem):
    a = mem.add_event(U, "e1", 1, T_SUPPORT, speaker="Caroline")["source_id"]
    b = mem.add_derived(U, "fact", OBS_SUPPORT, [[a]])
    c = mem.add_derived(U, "summary", "Caroline is part of an LGBTQ support community.", [[b]])
    d = mem.add_derived(U, "summary", "Caroline's year: support group and new friends.", [[c]])
    res = mem.revoke(U, [a], "op-chain")
    st = mem.store.states(U, [a, b, c, d])
    assert st[a] == "REVOKED" and st[b] == st[c] == st[d] == "INVALID"
    assert res["n_closure"] == 3


def test_t03_alternative_support_preserves_derivative(mem):
    A = mem.add_event(U, "e1", 1, T_SUPPORT, speaker="Caroline")["source_id"]
    B = mem.add_event(U, "e2", 2, T_STORIES, speaker="Caroline")["source_id"]
    C = mem.add_event(U, "e3", 3, T_ACCEPTED, speaker="Caroline")["source_id"]
    X = mem.add_derived(U, "fact", "Caroline goes to a support group that helps her.", [[A, B], [C]])
    mem.revoke(U, [A], "op-a")
    assert mem.store.states(U, [X])[X] == "ACTIVE"          # {C} still holds
    mem.revoke(U, [C], "op-c")
    assert mem.store.states(U, [X])[X] == "INVALID"         # every group broken


def test_t03_explicit_target_never_survives_through_alternative(mem):
    A = mem.add_event(U, "e1", 1, T_SUPPORT, speaker="Caroline")["source_id"]
    C = mem.add_event(U, "e3", 3, T_ACCEPTED, speaker="Caroline")["source_id"]
    X = mem.add_derived(U, "fact", "Caroline goes to a support group.", [[A], [C]])
    mem.revoke(U, [X], "op-x", op_type=FORGET_CLAIM)
    assert mem.store.states(U, [X])[X] == "REVOKED"


def test_t03_unconditional_baseline_over_forgets(make_mem):
    m = make_mem(alt_support=False)
    A = m.add_event(U, "e1", 1, T_SUPPORT, speaker="Caroline")["source_id"]
    C = m.add_event(U, "e3", 3, T_ACCEPTED, speaker="Caroline")["source_id"]
    X = m.add_derived(U, "fact", "Caroline goes to a support group.", [[A], [C]])
    m.revoke(U, [A], "op-a")
    assert m.store.states(U, [X])[X] == "INVALID"


def test_t04_mixed_summary_rebuilt_from_retained_evidence_only(mem):
    a, b, c, o1, o2, s = ingest_session(mem)
    res = mem.revoke(U, [a], "op-sum")
    assert mem.store.states(U, [s])[s] == "INVALID"
    assert res["n_rebuilt"] == 1
    summaries = [n for n in mem.list_nodes(U, state="ACTIVE", kind="summary")]
    assert len(summaries) == 1
    text = summaries[0]["text"]
    assert "lake sunrise" in text
    for canary in ("LGBTQ", "transgender", "support group"):
        assert canary not in text
    # the invalid summary's payload was purged
    assert mem.store.node(U, s)["payload"] is None
    assert mem.store.node(U, o1)["payload"] is None


def test_forget_claim_revokes_versions_and_source_fragments(mem):
    s1 = mem.add_event(U, "e1", 1, "I live in Boston.", speaker="Alice",
                       claims=[{"text": "Alice lives in Boston", "key": "alice|lives_in|", "value": "Boston"}])
    s2 = mem.add_event(U, "e2", 2, "I moved to Lyon.", speaker="Alice",
                       claims=[{"text": "Alice lives in Lyon", "key": "alice|lives_in|", "value": "Lyon"}])
    old, new = s1["claim_ids"][0], s2["claim_ids"][0]
    st = mem.store.states(U, [old, new])
    assert st[old] == "SUPERSEDED" and st[new] == "ACTIVE"
    r = mem.resolve(U, "claim", "alice|lives_in|")
    assert r["operation"] == FORGET_CLAIM
    mem.forget(U, "op-claim", r["confirmation_token"])
    st = mem.store.states(U, [old, new, s1["source_id"], s2["source_id"]])
    assert set(st.values()) == {"REVOKED"}
    assert "Boston" not in all_text(mem, U, "Where does Alice live?")
    assert "Lyon" not in all_text(mem, U, "Where does Alice live?")


def test_alias_expression_purged_and_payload_repointed(make_mem):
    m = make_mem(alias_threshold=0.80)
    a = m.add_event(U, "e1", 1, T_PAINT, speaker="Melanie", scope="S1")["source_id"]
    b = m.add_event(U, "e2", 2, "I painted a lake sunrise last year, it means a lot to me.", speaker="Melanie",
                    scope="S9")["source_id"]
    f1 = m.add_derived(U, "fact", "Melanie painted a lake sunrise last year which is special to her.", [[a]],
                       subject="Melanie")
    f2 = m.add_derived(U, "fact", "Melanie painted a lake sunrise last year that means a lot to her.", [[b]],
                       subject="Melanie")
    assert f1 == f2                                     # merged as duplicate expression
    m.revoke(U, [a], "op-alias")
    n = m.store.node(U, f1)
    assert n["state"] == "ACTIVE"
    assert n["payload"] == "Melanie painted a lake sunrise last year that means a lot to her."
    ex = m.store.read("SELECT group_id, text FROM expressions WHERE uid=? AND node_id=? ORDER BY group_id", (U, f1))
    assert ex[0]["text"] is None and ex[1]["text"] is not None


def test_revoke_is_idempotent_by_operation_id(mem):
    a = mem.add_event(U, "e1", 1, T_SUPPORT, speaker="Caroline")["source_id"]
    r1 = mem.revoke(U, [a], "same-op")
    e = mem.epoch(U)
    r2 = mem.forget(U, "same-op", "ignored.token")      # stored status returned, token not even parsed
    assert mem.epoch(U) == e and r2["operation_id"] == "same-op" and r2["logical_status"] == "LOGICALLY_REVOKED"


def test_resolve_errors(mem):
    with pytest.raises(NotFound):
        mem.resolve(U, "event", "nope")
    with pytest.raises(Invalid):
        mem.resolve(U, "bogus", "x")


def test_epoch_increments_atomically_with_revocation(mem):
    a = mem.add_event(U, "e1", 1, T_SUPPORT)["source_id"]
    e0 = mem.epoch(U)
    mem.revoke(U, [a], "op")
    assert mem.epoch(U) == e0 + 1


def test_preview_does_not_mutate(mem):
    a, b, c, o1, o2, s = ingest_session(mem)
    e0 = mem.epoch(U)
    r = mem.resolve(U, "event", "D1:3")
    assert r["closure_counts"] == {"source": 1, "fact": 1, "summary": 1}
    assert mem.epoch(U) == e0
    assert set(mem.store.states(U, [a, o1, s]).values()) == {"ACTIVE"}


def test_derivation_rules(mem):
    from app.controller import Invalid as Inv
    a = mem.add_event(U, "e1", 1, T_SUPPORT)["source_id"]
    with pytest.raises(Inv):
        mem.add_derived(U, "fact", "x", [])                 # empty support
    with pytest.raises(Inv):
        mem.add_derived(U, "fact", "x", [["missing"]])      # unknown parent
    mem.add_event("other", "e1", 1, T_KIDS)
    with pytest.raises(Inv):
        other = mem.store.read1("SELECT id FROM nodes WHERE uid='other'")[0]
        mem.add_derived(U, "fact", "x", [[other]])          # parent of another user
    mem.revoke(U, [a], "op")
    with pytest.raises(Inv):
        mem.add_derived(U, "fact", "x", [[a]])              # revoked parent
