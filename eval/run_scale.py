"""E4: retrieval latency and revocation cost at 1k / 10k / 50k nodes (NFR-04).

Memory nodes are real LongMemEval-S chat turns (user and assistant), queries are
the 500 LongMemEval questions.  CLEAR retrieval (pool 50 -> SQL eligibility
recheck -> rerank -> top-8) is compared with a vector-only baseline (cosine top-8
over the same in-memory matrix, no recheck).  Both run warm, single thread.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np

from eval.adapters import file_sha256, load_longmemeval
from eval.common import LME_S_PATH, RUNS, EmbCache, eval_settings, manifest, write_json
from app.controller import ClearMemory


def lme_turns(insts, seed=11):
    seen, sessions = set(), []
    for x in insts:
        for sid, date, turns in x.sessions:
            if sid in seen:
                continue
            seen.add(sid)
            sessions.append((sid, date, turns))
    random.Random(seed).shuffle(sessions)
    out = []
    for sid, date, turns in sessions:
        for j, t in enumerate(turns):
            txt = (t.get("content") or "").strip()
            if txt:
                out.append((sid, j, t["role"], txt[:400], date))   # first 400 chars: keeps the 50k-node embedding pass within CPU budget
    return out, len(sessions)


def pct(a, q):
    return float(np.percentile(np.asarray(a), q))


def run(args):
    insts = load_longmemeval(LME_S_PATH)
    turns, n_sessions = lme_turns(insts)
    sizes = [int(x) for x in args.sizes.split(",")]
    need = turns[:max(sizes)]
    emb = EmbCache(RUNS / "emb_lme.npz")
    t0 = time.time()
    emb.ensure([f"{r}: {t}" for _, _, r, t, _ in need] + [x.question for x in insts])
    embed_s = time.time() - t0
    if args.embed_only:
        print("embedded", len(need), "turns in", round(embed_s), "s")
        return
    qv = [emb.get(x.question) for x in insts]
    results = {"n_unique_sessions": n_sessions, "n_unique_turns": len(turns), "embed_seconds": embed_s,
               "by_size": {}}
    for N in sizes:
        db = f"/tmp/scale-{N}.db"
        for suf in ("", "-wal", "-shm", ".journal", ".key"):
            Path(db + suf).unlink(missing_ok=True)
        m = ClearMemory(eval_settings(db))
        uid = "lme"
        t1 = time.time()
        sid_nodes = {}
        for seq, (sid, j, role, txt, date) in enumerate(need[:N]):
            r = m.add_event(uid, f"{sid}:{j}", seq, txt, speaker=role, scope=sid,
                            vector=emb.get(f"{role}: {txt}"))
            sid_nodes.setdefault(sid, []).append(r["source_id"])
        ingest_s = time.time() - t1
        m.retrieve(uid, "", 8, qv=qv[0])                     # warm the vector cache
        lat_p, lat_v = [], []
        for rep in range(args.reps):
            for v in qv:
                a = time.perf_counter()
                m.retriever.search(uid, v, top_k=8)
                lat_p.append((time.perf_counter() - a) * 1000)
                a = time.perf_counter()
                m.retriever.vector_only(uid, v, 8, ("source", "fact", "summary"))
                lat_v.append((time.perf_counter() - a) * 1000)
        # cold rebuild of the cache after a mutation (what a query right after a forget pays)
        cold = []
        rng = random.Random(7)
        sids = list(sid_nodes)
        rng.shuffle(sids)
        commit, cleanup, closure = [], [], []
        for k, sid in enumerate(sids[:args.revocations]):
            r = m.revoke(uid, sid_nodes[sid], f"op{k}")
            commit.append(r["commit_ms"])
            cleanup.append(r["cleanup_ms"])
            closure.append(r["n_targets"] + r["n_closure"])
            a = time.perf_counter()
            m.retriever.search(uid, qv[k % len(qv)], top_k=8)
            cold.append((time.perf_counter() - a) * 1000)
        db_bytes = m.store.physical_bytes()
        m.close()
        res = {"ingest_s": ingest_s, "ingest_per_event_ms": 1000 * ingest_s / N,
               "clear_ms": {"p50": pct(lat_p, 50), "p95": pct(lat_p, 95), "mean": float(np.mean(lat_p))},
               "vector_ms": {"p50": pct(lat_v, 50), "p95": pct(lat_v, 95), "mean": float(np.mean(lat_v))},
               "overhead_p95_pct": 100 * (pct(lat_p, 95) / pct(lat_v, 95) - 1),
               "overhead_p50_pct": 100 * (pct(lat_p, 50) / pct(lat_v, 50) - 1),
               "cold_after_forget_ms": {"p50": pct(cold, 50), "p95": pct(cold, 95)},
               "revoke_commit_ms": {"p50": pct(commit, 50), "p95": pct(commit, 95)},
               "cleanup_ms": {"p50": pct(cleanup, 50), "p95": pct(cleanup, 95)},
               "closure_size_mean": float(np.mean(closure)), "db_bytes": db_bytes,
               "n_queries": len(lat_p)}
        results["by_size"][N] = res
        print(N, {k: res[k] for k in ("clear_ms", "vector_ms", "overhead_p95_pct", "revoke_commit_ms", "cleanup_ms")},
              flush=True)
        Path(db).unlink(missing_ok=True)
    write_json(RUNS / "e4" / "scale.json", results)
    write_json(RUNS / "e4" / "manifest.json", manifest({"experiment": "E4 scale", "sizes": sizes, "reps": args.reps,
                                                        "lme_sha256": file_sha256(LME_S_PATH)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,10000,50000")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--revocations", type=int, default=50)
    ap.add_argument("--embed-only", action="store_true")
    run(ap.parse_args())
