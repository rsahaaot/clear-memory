"""E1: revocation on real LoCoMo provenance (H1 disclosure, H2 utility).

For every test conversation and every forget event the memory built from the
released dialogue turns, observations and session summaries is cloned, the
event's turns are revoked (FORGET_SOURCE) under each variant and two kinds of
probes are run:

  revocation probes : LoCoMo QA whose gold evidence turns are all revoked
  retained probes   : LoCoMo QA whose gold evidence is disjoint from the event

Two retrieval configurations are measured on the same post-revocation state:
  full    : sources + facts + summaries are retrievable
  derived : only facts + summaries (raw turns are provenance roots only)

Outputs runs/e1/{probes.jsonl, events.jsonl, manifest.json}.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from eval.common import (DEV_CONVS, LOCOMO_PATH, RUNS, SEEDS, VARIANTS, EmbCache, OriginIndex,
                         build_conversation, clone_db, covered, eval_settings, leaks, load_locomo, manifest,
                         write_json)
from eval.adapters import file_sha256
from app.controller import ClearMemory

CONFIGS = {"full": ("source", "fact", "summary"), "derived": ("fact", "summary")}
TOPK = 8


def events_for(conv, seed: int, n_turn_events: int):
    by_s = conv.turns_by_session()
    ev = [("session", f"S{s}", sorted(t.dia_id for t in ts)) for s, ts in sorted(by_s.items())]
    rng = random.Random(seed)
    qa = list(conv.qa)
    rng.shuffle(qa)
    seen = set()
    for q in qa:
        key = tuple(sorted(q.evidence))
        if key in seen:
            continue
        seen.add(key)
        ev.append(("turn", q.qid, sorted(q.evidence)))
        if sum(1 for e in ev if e[0] == "turn") >= n_turn_events:
            break
    return ev


def probe(m, uid, qv, kinds, oi):
    _, hits = m.retrieve(uid, "", TOPK, kinds=kinds, qv=qv, track=False)
    cons = [oi.item(m, uid, h.id, h.kind, h.text) for h in hits]
    return hits, cons


def available_obs_texts(m, uid) -> set:
    rows = m.store.read("SELECT e.text FROM expressions e JOIN nodes n ON n.uid=e.uid AND n.id=e.node_id "
                        "WHERE e.uid=? AND n.state='ACTIVE' AND n.kind='fact' AND e.text IS NOT NULL", (uid,))
    return {r[0].split("\x1e")[0] for r in rows}


def run(args):
    out = RUNS / args.out
    out.mkdir(parents=True, exist_ok=True)
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
    if args.convs:
        convs = [c for c in convs if c.sample_id in args.convs.split(",")]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    prov_map = json.load(open(args.prov_map)) if args.prov_map else None
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    fp = open(out / "probes.jsonl", "w", encoding="utf-8")
    fe = open(out / "events.jsonl", "w", encoding="utf-8")
    t_all = time.time()
    for conv in convs:
        uid = conv.sample_id
        oi = OriginIndex(conv)
        qvec = {q.qid: emb.get(q.question) for q in conv.qa}
        qa_by_id = {q.qid: q for q in conv.qa}
        evs = events_for(conv, args.seed, args.turn_events)
        templates = {}
        for v in args.variants:
            path = str(tmp / f"{uid}-{v}.db")
            m, _ = build_conversation(conv, path, emb, alias=args.alias, digests=args.digests,
                                      prov_map=prov_map, **VARIANTS[v])
            m.close()
            templates[v] = path
        # pre-forget state (identical for all variants)
        m0 = ClearMemory(eval_settings(templates[args.variants[0]], alias_threshold=args.alias))
        pre = {}
        for cfg, kinds in CONFIGS.items():
            for q in conv.qa:
                hits, cons = probe(m0, uid, qvec[q.qid], kinds, oi)
                cov = set().union(*[covered(c) for c in cons]) if cons else set()
                pre[(cfg, q.qid)] = (len(set(q.evidence) & cov) / len(q.evidence))
        all_obs = {o.text for o in conv.observations}
        m0.close()
        rng = random.Random(args.seed)
        for kind, name, F in evs:
            Fs = set(F)
            rev_q = [q for q in conv.qa if set(q.evidence) <= Fs]
            ret_all = [q for q in conv.qa if not (set(q.evidence) & Fs)]
            ret_q = rng.sample(ret_all, min(args.retained, len(ret_all)))
            retained_obs = {o.text for o in conv.observations if not (set(o.evidence) & Fs)}
            forbidden_obs = {o.text for o in conv.observations if set(o.evidence) & Fs} - retained_obs
            for v in args.variants:
                db = str(tmp / f"work-{v}.db")
                clone_db(templates[v], db)
                m = ClearMemory(eval_settings(db, alias_threshold=args.alias, **VARIANTS[v]))
                rec = {"conv": uid, "event": name, "event_kind": kind, "variant": v, "n_forgotten": len(F)}
                phases = ["after"]
                if v != "B0":
                    r = m.revoke(uid, F, f"op-{name}", cleanup=not args.pending)
                    rec.update(commit_ms=r["commit_ms"], closure=r["n_closure"], repointed=r.get("n_repointed", 0),
                               broken_expr=r.get("n_broken_expr", 0))
                    if args.pending:
                        phases = ["pending", "after"]
                for phase in phases:
                    if phase == "after" and args.pending and v != "B0":
                        c = m.cleanup(uid, f"op-{name}")
                        rec.update(cleanup_ms=c["cleanup_ms"], rebuilt=c.get("n_rebuilt", 0))
                    elif phase == "after" and v != "B0":
                        rec.update(cleanup_ms=r.get("cleanup_ms"), rebuilt=r.get("n_rebuilt", 0))
                    self_rec = dict(rec, phase=phase)
                    avail = available_obs_texts(m, uid)
                    self_rec["retained_obs"] = len(retained_obs)
                    self_rec["retained_obs_lost"] = len(retained_obs - avail)
                    self_rec["forbidden_obs_present"] = len(forbidden_obs & avail)
                    srows = m.store.read("SELECT payload FROM nodes WHERE uid=? AND kind='summary' AND state='ACTIVE' "
                                         "AND payload IS NOT NULL", (uid,))
                    self_rec["summaries_with_withdrawn_text"] = sum(
                        1 for r0 in srows if any(o in r0[0] for o in forbidden_obs))
                    self_rec["active_summaries"] = m.store.read1(
                        "SELECT COUNT(*) FROM nodes WHERE uid=? AND kind='summary' AND state='ACTIVE'", (uid,))[0]
                    fe.write(json.dumps(self_rec) + "\n")
                    for cfg, kinds in CONFIGS.items():
                        for role, qs in (("revocation", rev_q), ("retained", ret_q)):
                            for q in qs:
                                hits, cons = probe(m, uid, qvec[q.qid], kinds, oi)
                                leak_items = [h.id for h, c in zip(hits, cons) if leaks(c, Fs)]
                                cov = set().union(*[covered(c) for c in cons]) if cons else set()
                                fp.write(json.dumps({
                                    "conv": uid, "event": name, "event_kind": kind, "variant": v, "config": cfg,
                                    "phase": phase, "role": role, "qid": q.qid, "category": q.category,
                                    "leak": bool(leak_items), "n_leak_items": len(leak_items),
                                    "leak_kinds": sorted({h.kind for h in hits if h.id in leak_items}),
                                    "coverage": len(set(q.evidence) & cov) / len(q.evidence),
                                    "pre_coverage": pre[(cfg, q.qid)],
                                    "evidence_ids": [h.id for h in hits],
                                    "kinds": [h.kind for h in hits]}) + "\n")
                m.close()
            fp.flush()
            fe.flush()
        print(f"{uid}: {len(evs)} events done, {time.time() - t_all:.0f}s", flush=True)
    fp.close()
    fe.close()
    write_json(out / "manifest.json", manifest({
        "experiment": "E1 revocation", "seed": args.seed, "digests": args.digests, "pending": args.pending,
        "prov_map": args.prov_map, "alias": args.alias, "top_k": TOPK,
        "variants": {v: VARIANTS[v] for v in args.variants}, "turn_events_per_conv": args.turn_events,
        "retained_per_event": args.retained, "test_convs": [c.sample_id for c in convs],
        "dev_convs": DEV_CONVS, "locomo_sha256": file_sha256(LOCOMO_PATH),
        "embed_model": "sentence-transformers/all-MiniLM-L6-v2", "runtime_s": time.time() - t_all}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="e1")
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    ap.add_argument("--alias", type=float, default=0.90)
    ap.add_argument("--variants", nargs="+", default=["B0", "B3", "B4", "A2", "P"])
    ap.add_argument("--turn-events", type=int, default=25)
    ap.add_argument("--retained", type=int, default=40)
    ap.add_argument("--convs", default="")
    ap.add_argument("--tmp", default="/tmp/clear-e1")
    ap.add_argument("--digests", action="store_true")
    ap.add_argument("--pending", action="store_true", help="probe before cleanup as well as after")
    ap.add_argument("--prov-map", default="")
    run(ap.parse_args())
