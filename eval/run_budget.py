"""E2: budget-constrained retention (H3).

Per test conversation and seed, LoCoMo questions are split in half: an access
stream (retrieved with access tracking, which feeds recency/frequency) and an
evaluation set.  The memory is then compacted to 25/50/75% of its active bytes
with FIFO, LRU, decay-only or CLEAR utility eviction, and the evaluation
questions are scored by gold-evidence coverage@8 (fraction of gold turns whose
content is reachable through the retrieved items' provenance).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from eval.common import (DEV_CONVS, LOCOMO_PATH, RUNS, SEEDS, EmbCache, OriginIndex, build_conversation,
                         clone_db, covered, eval_settings, load_locomo, manifest, write_json)
from app.controller import ClearMemory

POLICIES = ["fifo", "lru", "decay", "utility"]
CONFIGS = {"full": ("source", "fact", "summary"), "derived": ("fact", "summary")}


def coverage(m, uid, q, emb, oi, kinds):
    _, hits = m.retrieve(uid, "", 8, kinds=kinds, qv=emb.get(q.question), track=False)
    cov = set()
    for h in hits:
        cov |= covered(oi.item(m, uid, h.id, h.kind, h.text))
    return len(set(q.evidence) & cov) / len(q.evidence)


def run(args):
    out = RUNS / args.out
    out.mkdir(parents=True, exist_ok=True)
    convs = load_locomo(LOCOMO_PATH)
    if args.dev:
        convs = [c for c in convs if c.sample_id in DEV_CONVS]
    else:
        convs = [c for c in convs if c.sample_id not in DEV_CONVS]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    weights = json.loads(args.weights) if args.weights else {}
    f = open(out / "budget.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    for conv in convs:
        uid = conv.sample_id
        oi = OriginIndex(conv)
        tpl = str(tmp / f"{uid}.db")
        m, _ = build_conversation(conv, tpl, emb, alias=0.90)
        m.close()
        now = max(conv.session_time.values()) + 86400.0
        for seed in args.seeds:
            rng = random.Random(seed)
            qa = list(conv.qa)
            rng.shuffle(qa)
            half = len(qa) // 2
            access, evalq = qa[:half], qa[half:]
            base = str(tmp / f"{uid}-s{seed}-acc.db")
            clone_db(tpl, base)
            m = ClearMemory(eval_settings(base, track_access=True, **weights))
            for q in access:
                m.retrieve(uid, "", 8, now=now, qv=emb.get(q.question), track=True)
            total = m.store.active_bytes(uid, m.s.metadata_bytes)
            ref = {cfg: [coverage(m, uid, q, emb, oi, k) for q in evalq] for cfg, k in CONFIGS.items()}
            m.close()
            for cfg in CONFIGS:
                f.write(json.dumps({"conv": uid, "seed": seed, "policy": "none", "budget": 1.0, "config": cfg,
                                    "coverage": ref[cfg], "evicted": 0, "total_bytes": total}) + "\n")
            for b in args.budgets:
                for pol in POLICIES:
                    db = str(tmp / "work.db")
                    clone_db(base, db)
                    m = ClearMemory(eval_settings(db, **weights))
                    r = m.compact(uid, int(total * b), policy=pol, now=now)
                    kinds = {}
                    for nid in r["evicted_ids"]:
                        k = m.store.node(uid, nid)["kind"]
                        kinds[k] = kinds.get(k, 0) + 1
                    for cfg, k in CONFIGS.items():
                        f.write(json.dumps({"conv": uid, "seed": seed, "policy": pol, "budget": b, "config": cfg,
                                            "coverage": [coverage(m, uid, q, emb, oi, k) for q in evalq],
                                            "evicted": r["evicted"], "evicted_kinds": kinds,
                                            "after_bytes": r["active_bytes_after"], "total_bytes": total,
                                            "feasible": r["feasible"]}) + "\n")
                    m.close()
            f.flush()
        print(uid, f"{time.time() - t0:.0f}s", flush=True)
    f.close()
    write_json(out / "manifest.json", manifest({"experiment": "E2 budget", "seeds": args.seeds,
                                                "budgets": args.budgets, "policies": POLICIES,
                                                "weights_override": weights, "dev": args.dev,
                                                "runtime_s": time.time() - t0}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="e2")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--weights", default="")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--tmp", default="/tmp/clear-e2")
    run(ap.parse_args())
