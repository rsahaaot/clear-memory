"""Property tests: the content-level closure equals an independent full recomputation.

Oracle (written without reference to app.provenance): with revoked set R,
  alive(node)        = node not in R and (node is a source or some group alive)      [alt mode]
                       node not in R and (node is a source or every group alive)     [unconditional]
  alive_group(n, g)  = every parent p of the group is alive and, if p is derived,
                       the expression of p that the child consumed (group 0, the one
                       served when the child was created) is an alive group of p.
Expressions are first-class: a child built from p's group-0 wording dies when that
group dies even if p survives through another group.
"""
from __future__ import annotations

import itertools
import random

from hypothesis import HealthCheck, given, settings, strategies as st

from app import provenance as prov
from app.config import load_settings
from app.controller import ClearMemory


def oracle(n_src, derived, revoked, alt):
    groups_of = dict(derived)
    alive_node, alive_grp = {}, {}
    for i in range(n_src):
        alive_node[i] = i not in revoked
    for node, groups in derived:
        ga = []
        for gi, g in enumerate(groups):
            ok = all(alive_node[p] and (p < n_src or alive_grp[(p, 0)]) for p in g)
            alive_grp[(node, gi)] = ok
            ga.append(ok)
        alive_node[node] = node not in revoked and (any(ga) if alt else all(ga))
        if not alive_node[node]:
            for gi in range(len(groups)):
                alive_grp[(node, gi)] = False
    return {k for k, v in alive_node.items() if v}, {k for k, v in alive_grp.items() if v}


@st.composite
def dags(draw):
    n_src = draw(st.integers(1, 6))
    n_der = draw(st.integers(1, 10))
    derived = []
    for j in range(n_der):
        node = n_src + j
        groups = []
        for _ in range(draw(st.integers(1, 3))):
            size = draw(st.integers(1, min(3, node)))
            groups.append(sorted(draw(st.sets(st.integers(0, node - 1), min_size=1, max_size=size))))
        derived.append((node, groups))
    total = n_src + n_der
    revoked = draw(st.lists(st.sets(st.integers(0, total - 1), min_size=1, max_size=3), min_size=1, max_size=3))
    return n_src, derived, revoked


_UID = itertools.count()
_MEM = {}


def _memory(alt):
    if alt not in _MEM:
        _MEM[alt] = ClearMemory(load_settings(db_path=":memory:", llm_backend="none", alt_support=alt,
                                              rebuild_summaries=False))
    return _MEM[alt]


def _build(m, uid, n_src, derived, vec):
    ids = {}
    for i in range(n_src):
        ids[i] = m.add_event(uid, f"e{i}", i, f"source turn {i}", vector=vec)["source_id"]
    for node, groups in derived:
        ids[node] = m.add_derived(uid, "fact", f"derived fact {node} g0", [[ids[p] for p in g] for g in groups],
                                  vector=vec)
        # give every extra group its own wording so expression changes are observable
        with m.store.tx() as c:
            for gi in range(1, len(groups)):
                c.execute("UPDATE expressions SET text=? WHERE uid=? AND node_id=? AND group_id=?",
                          (f"derived fact {node} g{gi}", uid, ids[node], gi))
    return ids


def _check(m, uid, ids, n_src, derived, revoked, alt):
    exp_nodes, exp_groups = oracle(n_src, derived, revoked, alt)
    st_ = m.store.states(uid, list(ids.values()))
    got = {k for k, v in ids.items() if st_[v] == "ACTIVE"}
    assert got == exp_nodes
    inv = {v: k for k, v in ids.items()}
    for node, groups in derived:
        if node not in exp_nodes:
            continue
        r = m.store.node(uid, ids[node])
        alive = sorted(g for g in range(len(groups)) if (node, g) in exp_groups)
        assert r["expr_group"] == alive[0], (node, r["expr_group"], alive)
        assert r["payload"] == f"derived fact {node} g{alive[0]}"
    with m.store.tx() as c:
        assert prov.check_content_invariant(c, uid) == []


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dags(), st.booleans())
def test_content_closure_equals_oracle_immediately_after_commit(case, alt):
    """Checked right after each commit with cleanup disabled (logical state only)."""
    n_src, derived, rev_batches = case
    m = _memory(alt)
    uid = f"u{next(_UID)}"
    vec = m.embed(["x"])[0]
    ids = _build(m, uid, n_src, derived, vec)
    revoked = set()
    for b, batch in enumerate(rev_batches):
        live = [x for x in batch if m.store.states(uid, [ids[x]])[ids[x]] not in ("REVOKED", "INVALID")]
        if not live:
            continue
        m.revoke(uid, [ids[x] for x in live], f"op{b}", cleanup=False)
        revoked |= set(live)
        _check(m, uid, ids, n_src, derived, revoked, alt)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dags())
def test_counter_closure_equals_reference_closure(case):
    n_src, derived, rev_batches = case
    targets_all = sorted(set().union(*rev_batches))
    results = []
    for impl in (prov.closure, prov.closure_reference):
        m = ClearMemory(load_settings(db_path=":memory:", llm_backend="none", rebuild_summaries=False))
        vec = m.embed(["x"])[0]
        ids = _build(m, "u", n_src, derived, vec)
        with m.store.tx() as c:
            impl(c, "u", [ids[x] for x in targets_all])
        st_ = m.store.states("u", list(ids.values()))
        results.append(({k: st_[v] for k, v in ids.items()},
                        {k: m.store.node("u", v)["payload"] for k, v in ids.items()}))
        m.close()
    assert results[0] == results[1]


def test_large_random_graph_consistency():
    rng = random.Random(7)
    m = ClearMemory(load_settings(db_path=":memory:", llm_backend="none", rebuild_summaries=False))
    vec = m.embed(["random graph node"])[0]
    n_src = 120
    derived = []
    for node in range(n_src, 300):
        derived.append((node, [sorted(rng.sample(range(node), rng.randint(1, 3))) for _ in range(rng.randint(1, 3))]))
    ids = _build(m, "big", n_src, derived, vec)
    revoked = set()
    for b in range(20):
        x = rng.randrange(300)
        if m.store.states("big", [ids[x]])[ids[x]] in ("REVOKED", "INVALID"):
            continue
        m.revoke("big", [ids[x]], f"op{b}", cleanup=False)
        revoked.add(x)
    _check(m, "big", ids, n_src, derived, revoked, True)
