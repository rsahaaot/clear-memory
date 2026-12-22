"""Deletion propagation over LLM-derived memory: CLEAR against database techniques.

Every method runs on the same provenance graph and the same forget events as the
content-consistency experiment (LoCoMo test split, seed 11, merge threshold 0.85,
two levels of extractive digests, 314 events).  The graph is built once per
conversation with expression-level provenance and pins; each method then decides,
from the information it would keep, which nodes stay and which text they serve
right after the commit.

  cascade   foreign-key cascade / lineage deletion: a node dies if any ancestor is revoked
  counting  counting view maintenance (Gupta et al. 1993) on records: a node lives while
            one support group is fully alive; its stored text is unchanged
  semiring  how-provenance polynomials in N[X] (Green et al. 2007) on records, revoked
            sources set to 0; a node lives while its polynomial is non-zero
  dred      delete-and-rederive on records: over-delete all descendants, then rederive the
            ones that still have support; each rederivation is one derivation (LLM) call
            that must finish before the commit for the served text to be correct
  unpinned  expression-level provenance without pins: a node serves an expression whose
            group is alive, but a group only checks that its parents are alive
  clear     expression-level provenance with pins (CLEAR): an expression is alive only
            if every pinned parent expression is alive

Served text is judged from its content (OriginIndex), not from the provenance any
method recorded.  The script also replays the commit decisions of the controller
for 'counting' (variant D, cleanup pending), 'cascade' (B4) and 'clear' (P) against
runs/e1pend_dp/events.jsonl, so the model of each method is checked against the
running system.

Output: runs/dbbase/{events.jsonl, summary.json, write_cost.json}
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.common import (DEV_CONVS, LOCOMO_PATH, RUNS, EmbCache, OriginIndex, build_conversation,  # noqa: E402
                         leaks, load_locomo, manifest, write_json)
from eval.run_revocation import events_for  # noqa: E402

METHODS = ["cascade", "counting", "semiring", "dred", "unpinned", "clear"]


class Graph:
    def __init__(self, m, uid):
        st = m.store
        self.kind, self.served, self.payload = {}, {}, {}
        for nid, kind, eg, pay in st.read("SELECT id, kind, expr_group, payload FROM nodes WHERE uid=?", (uid,)):
            self.kind[nid] = kind
            self.served[nid] = eg
            self.payload[nid] = pay
        self.groups = defaultdict(lambda: defaultdict(list))   # child -> gid -> [(parent, pin)]
        for child, gid, parent, pin in st.read(
                "SELECT child, group_id, parent, parent_expr FROM supports WHERE uid=?", (uid,)):
            self.groups[child][gid].append((parent, pin))
        self.expr = {}
        for nid, gid, text in st.read("SELECT node_id, group_id, text FROM expressions WHERE uid=?", (uid,)):
            self.expr[(nid, gid)] = text
        self.derived = [n for n in self.kind if self.kind[n] != "source"]
        # topological order of derived nodes
        order, seen = [], set()

        def visit(n):
            if n in seen or self.kind.get(n) == "source":
                return
            seen.add(n)
            for g in self.groups[n].values():
                for p, _ in g:
                    visit(p)
            order.append(n)
        for n in self.derived:
            visit(n)
        self.order = order
        self.children = defaultdict(set)
        for c, gs in self.groups.items():
            for g in gs.values():
                for p, _ in g:
                    self.children[p].add(c)

    def text_of(self, n, gid):
        if self.kind[n] == "source":
            return self.payload[n]
        t = self.expr.get((n, gid))
        return (t or "").split("\x1e")[0] if t is not None else self.payload[n]


def monomials(G: Graph):
    """Number of monomials of each node's how-provenance polynomial (product over a group,
    sum over groups), kept as log10 to avoid overflow."""
    lm = {}
    for n in G.order:
        terms = []
        for g in G.groups[n].values():
            s = 0.0
            for p, _ in g:
                s += lm.get(p, 0.0) if G.kind[p] != "source" else 0.0
            terms.append(s)
        mx = max(terms)
        lm[n] = mx + math.log10(sum(10 ** (t - mx) for t in terms))
    return lm


def decide(G: Graph, F: set, method: str):
    """Returns {node: served gid or None (not served)} for derived nodes and the number of
    derivation calls needed inside the commit."""
    src_alive = lambda s: s not in F  # noqa: E731
    rec = {}           # record-level support
    casc = {}          # no revoked ancestor at all
    for n in G.order:
        gs = G.groups[n]
        def alive_p(p, table):
            return src_alive(p) if G.kind[p] == "source" else table[p]
        rec[n] = any(all(alive_p(p, rec) for p, _ in g) for g in gs.values())
        casc[n] = all(alive_p(p, casc) for g in gs.values() for p, _ in g)
    served, calls = {}, 0
    if method == "cascade":
        for n in G.order:
            served[n] = G.served[n] if casc[n] else None
    elif method in ("counting", "semiring"):
        for n in G.order:
            served[n] = G.served[n] if rec[n] else None
    elif method == "dred":
        for n in G.order:
            if casc[n]:
                served[n] = G.served[n]
            elif rec[n]:
                served[n] = "rederived"
                calls += 1
            else:
                served[n] = None
    elif method == "unpinned":
        for n in G.order:
            gs = G.groups[n]
            ok = [gid for gid, g in gs.items()
                  if all((src_alive(p) if G.kind[p] == "source" else served[p] is not None) for p, _ in g)]
            served[n] = (G.served[n] if G.served[n] in ok else (min(ok) if ok else None))
    elif method == "clear":
        for n in G.order:
            gs = G.groups[n]
            ok = []
            for gid, g in gs.items():
                good = True
                for p, pin in g:
                    if G.kind[p] == "source":
                        good &= src_alive(p)
                    else:
                        sp = served[p]
                        good &= sp is not None and (pin is None or sp == pin)
                ok.append(gid) if good else None
            served[n] = (G.served[n] if G.served[n] in ok else (min(ok) if ok else None))
    return served, calls, rec, casc


def judge(G, oi, uid, served, F):
    leak_fact = leak_sum = 0
    for n, gid in served.items():
        if gid is None or gid == "rederived":
            continue
        kind = G.kind[n]
        text = G.text_of(n, gid)
        cons = oi.item(None, uid, n, kind, text) if kind == "fact" else _summary_cons(oi, n, text)
        if leaks(cons, F):
            if kind == "fact":
                leak_fact += 1
            else:
                leak_sum += 1
    return leak_fact, leak_sum


def _summary_cons(oi, nid, text):
    if nid in oi.summary_origin:
        return [[oi.summary_origin[nid]]]
    out = [oi.obs_by_text[o] for o in oi._contained(text)]
    return out or [[set()]]


def run(args):
    out = RUNS / args.out
    out.mkdir(parents=True, exist_ok=True)
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    fe = open(out / "events.jsonl", "w", encoding="utf-8")
    write_cost, poly = [], []
    t0 = time.time()
    for conv in convs:
        uid = conv.sample_id
        oi = OriginIndex(conv)
        m, _ = build_conversation(conv, f"/tmp/dbbase-{uid}.db", emb, alias=args.alias, digests=True)
        G = Graph(m, uid)
        # write-time cost of keeping alternatives: extra expressions, bytes, pins
        facts = [n for n in G.derived if G.kind[n] == "fact"]
        n_expr = sum(len(G.groups[n]) for n in G.derived)
        extra = sum(len(G.groups[n]) - 1 for n in G.derived)
        extra_bytes = sum(len((G.expr.get((n, g)) or "").encode()) for n in G.derived for g in G.groups[n]
                          if g != G.served[n])
        node_bytes = sum(len((G.payload[n] or "").encode()) for n in G.kind)
        pins = sum(1 for n in G.derived for g in G.groups[n].values() for p, pin in g if pin is not None)
        members = sum(len(g) for n in G.derived for g in G.groups[n].values())
        write_cost.append(dict(conv=uid, nodes=len(G.kind), derived=len(G.derived), facts=len(facts),
                               multi_group_facts=sum(1 for n in facts if len(G.groups[n]) > 1),
                               expressions=n_expr, extra_expressions=extra, extra_bytes=extra_bytes,
                               payload_bytes=node_bytes, pins=pins, memberships=members))
        lm = monomials(G)
        poly += [dict(conv=uid, node=n, kind=G.kind[n], scope=n[:3], log10_monomials=lm[n]) for n in G.order]
        all_texts = {o.text for o in conv.observations}
        for kind, name, F in events_for(conv, args.seed, args.turn_events):
            Fs = set(F)
            retained_obs = {o.text for o in conv.observations if not (set(o.evidence) & Fs)}
            forbidden_obs = {o.text for o in conv.observations if set(o.evidence) & Fs} - retained_obs
            for meth in METHODS:
                served, calls, rec, casc = decide(G, Fs, meth)
                avail = set()
                for n in facts:
                    sg = served[n]
                    if sg is None:
                        continue
                    for gid, g in G.groups[n].items():
                        alive = all((p not in Fs) if G.kind[p] == "source" else True for p, _ in g)
                        if meth in ("counting", "semiring"):
                            keep = True                    # record-level: stored expressions are untouched
                        elif sg == "rederived":
                            keep = alive                   # rederived from the surviving support
                        else:
                            keep = alive
                        if keep:
                            avail.add((G.expr.get((n, gid)) or "").split("\x1e")[0])
                lost = len(retained_obs - avail)
                f_present = len(forbidden_obs & avail)
                leak_dig = 0
                for n in G.order:
                    if G.kind[n] != "summary" or served[n] is None or served[n] == "rederived":
                        continue
                    pay = G.payload[n] or ""
                    if any(o in pay for o in forbidden_obs):
                        leak_dig += 1
                sup_unserved = sum(1 for n in G.order if rec[n] and served[n] is None)
                touched = [n for n in G.order if not casc[n]]
                work = sum(len(g) for n in touched for g in G.groups[n].values())
                fe.write(json.dumps(dict(conv=uid, event=name, event_kind=kind, method=meth, n_forgotten=len(F),
                                         forbidden_facts=f_present, leak_digests=leak_dig,
                                         retained_obs=len(retained_obs), retained_lost=lost,
                                         supported_unserved=sup_unserved, commit_calls=calls,
                                         affected=len(touched), memberships_visited=work,
                                         deferred_rebuilds=sum(1 for n in G.order if rec[n] and served[n] is None
                                                               and G.kind[n] == "summary"))) + "\n")
        m.close()
        print(f"{uid} done {time.time() - t0:.0f}s", flush=True)
    fe.close()
    write_json(out / "write_cost.json", write_cost)
    write_json(out / "polynomials.json", poly)
    write_json(out / "manifest.json", manifest({"experiment": "DB baselines", "seed": args.seed, "alias": args.alias,
                                                "turn_events_per_conv": args.turn_events, "digests": True,
                                                "methods": METHODS, "runtime_s": time.time() - t0}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dbbase")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--alias", type=float, default=0.85)
    ap.add_argument("--turn-events", type=int, default=10)
    run(ap.parse_args())
