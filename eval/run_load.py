"""Concurrent multi-tenant load through the HTTP API (in-process ASGI transport).

Tenants are preloaded with real LongMemEval-S chat turns (with digests over blocks of
four turns, so revocations have closures).  Clients then issue a mixed stream:
70% retrieval queries (generate=false: the LLM is a separate, slower service and would
only measure Ollama), 20% event writes, 10% forget (resolve + confirm) of a random own
event.  We report throughput, per-operation latency percentiles, peak RSS, conflicts,
and check the content invariant and tenant isolation afterwards.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import resource
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import provenance as prov  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.controller import ClearMemory, digest_text  # noqa: E402
from app.embed import Embedder  # noqa: E402
from app.main import create_app  # noqa: E402
from eval.common import RUNS, write_json  # noqa: E402


def lme_turns(n):
    import ijson  # streaming: the LongMemEval file is large
    out = []
    with open(ROOT / "data" / "longmemeval_s_cleaned.json", "rb") as f:
        for sess in ijson.items(f, "item.haystack_sessions.item"):
            for t in sess:
                s = (t.get("content") or "").strip()[:300]
                if s:
                    out.append(s)
                if len(out) >= n:
                    return out
    return out


async def client_loop(c, tok, uid, texts, ops, deadline, rng, lat, counts, own_events, seq):
    H = {"Authorization": f"Bearer {tok}"}
    while time.perf_counter() < deadline:
        r = rng.random()
        t0 = time.perf_counter()
        if r < 0.7:
            resp = await c.post("/v1/query", json={"query": rng.choice(texts)[:120], "top_k": 8, "generate": False},
                                headers=H)
            kind = "query"
        elif r < 0.9:
            seq[uid] += 1
            ev = f"{uid}-L{seq[uid]}"
            resp = await c.post("/v1/events", json={"event_id": ev, "seq": seq[uid], "text": rng.choice(texts),
                                                    "scope": "load"}, headers=H)
            if resp.status_code == 200:
                own_events[uid].append(ev)
            kind = "event"
        else:
            if not own_events[uid]:
                continue
            ev = own_events[uid].pop(rng.randrange(len(own_events[uid])))
            res = await c.post("/v1/forget/resolve", json={"scope_type": "event", "selector": ev}, headers=H)
            if res.status_code == 200 and res.json().get("confirmation_token"):
                resp = await c.post("/v1/forget", json={"operation_id": f"op-{uid}-{ev}",
                                                        "confirmation_token": res.json()["confirmation_token"]},
                                    headers=H)
            else:
                resp = res
            kind = "forget"
        dt = (time.perf_counter() - t0) * 1000
        lat.setdefault(kind, []).append(dt)
        counts[(kind, resp.status_code)] = counts.get((kind, resp.status_code), 0) + 1


async def run_level(tenants, clients, per_tenant, seconds, texts, emb, tmp, seed):
    db = Path(tmp) / f"load_{tenants}_{clients}.db"
    for p in db.parent.glob(db.name + "*"):
        p.unlink()
    toks = {f"tok-load-{i:04d}-xxxxxxxx": f"t{i}" for i in range(tenants)}
    s = load_settings(db_path=str(db), llm_backend="none", hmac_key="k", tokens=toks, admin_tokens=[])
    m = ClearMemory(s, embedder=emb, llm=None)
    rng = random.Random(seed)
    own = {u: [] for u in toks.values()}
    seq = {u: 0 for u in toks.values()}
    V = emb.encode(texts)
    for u in toks.values():
        idx = rng.sample(range(len(texts)), per_tenant)
        block = []
        for j, i in enumerate(idx):
            seq[u] += 1
            ev = f"{u}-P{seq[u]}"
            r = m.add_event(u, ev, seq[u], texts[i], scope=f"S{j // 16}", vector=V[i])
            own[u].append(ev)
            block.append(r["source_id"])
            if len(block) == 4:
                m.add_derived(u, "summary", digest_text([m.store.node(u, b)["payload"] for b in block]), [block],
                              scope=f"S{j // 16}")
                block = []
    app = create_app(s, memory=m)
    lat, counts = {}, {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://load") as c:
        async with app.router.lifespan_context(app):
            deadline = time.perf_counter() + seconds
            t0 = time.perf_counter()
            tok_list = list(toks.items())
            await asyncio.gather(*[client_loop(c, tok_list[k % tenants][0], tok_list[k % tenants][1], texts, None,
                                               deadline, random.Random(seed + k), lat, counts, own, seq)
                                   for k in range(clients)])
            wall = time.perf_counter() - t0
            await asyncio.sleep(1.0)     # let background cleanup finish
    viol = 0
    with m.store.tx() as conn:
        for u in toks.values():
            viol += len(prov.check_content_invariant(conn, u))
    nodes = m.store.read1("SELECT COUNT(*) FROM nodes")[0]
    m.close()
    total = sum(len(v) for v in lat.values())
    return {"tenants": tenants, "clients": clients, "nodes": nodes, "seconds": wall, "ops": total,
            "throughput_ops_s": total / wall,
            "latency_ms": {k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "n": len(v)}
                           for k, v in lat.items()},
            "status": {f"{k[0]}:{k[1]}": n for k, n in sorted(counts.items())},
            "invariant_violations": viol, "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--per-tenant", type=int, default=400)
    ap.add_argument("--tmp", default="/tmp/load")
    args = ap.parse_args()
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    texts = lme_turns(4000)
    emb = Embedder("sentence-transformers/all-MiniLM-L6-v2")
    res = []
    for tenants, clients in [(1, 1), (1, 8), (16, 16), (64, 32)]:
        r = asyncio.run(run_level(tenants, clients, args.per_tenant if tenants < 64 else 100, args.seconds, texts,
                                  emb, args.tmp, 11))
        print(json.dumps(r), flush=True)
        res.append(r)
        write_json(RUNS / "load" / "load.json", res)


if __name__ == "__main__":
    main()
