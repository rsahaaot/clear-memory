"""Revocation cost and storage at scale, with the graph shape under control.

Graphs are layered provenance DAGs whose node payloads are real LongMemEval-S chat
turns (cycled; text only matters for storage and purge cost).  Parameters:

  N         sources (level 0)
  L         derived levels; level l holds N * r**l nodes (r = 0.5)
  f         fan-in: parents per support group, drawn from the level below within a
            locality window (consecutive memory, as digests of a conversation are)
  a         alternative-support density: each derived node gets 1 + Poisson(a) groups
  tenants   the nodes are split over this many tenants (closure is per tenant)

Experiment A (closure algorithms): for each shape, revoke random sources (1, 5 or 25
at a time) inside a transaction that is rolled back, timing the counter-based closure
and the re-evaluation closure on the same targets; record |V_a| (changed nodes),
memberships scanned and groups broken.
Experiment B (end-to-end at 100k-1M nodes): commit latency of ClearMemory.revoke
(closure, rules, jobs, audit, journal) and cleanup latency, RSS and bytes per node
split into payload, vectors, provenance metadata (supports + expressions) and
revocation metadata (rules, jobs, operations), using SQLite's dbstat.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import provenance as prov  # noqa: E402
from app.controller import ClearMemory  # noqa: E402
from app.store import Store  # noqa: E402
from eval.common import LME_S_PATH, RUNS, eval_settings, write_json  # noqa: E402

OUT = RUNS / "scale2"


def lme_texts(limit=60000):
    import ijson  # stream the large LongMemEval file instead of loading it whole
    out, seen = [], set()
    with open(LME_S_PATH, "rb") as f:
        for sess in ijson.items(f, "item.haystack_sessions.item"):
            for t in sess:
                s = (t.get("content") or "").strip()[:400]
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
                    if len(out) >= limit:
                        return out
    return out


def build(db, texts, N, L, f, a, tenants, seed, vectors=False, r=0.5, window=64):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    st = Store(db)
    conn = st.conn
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA journal_mode=WAL")
    vec = np.zeros(384, "<f4").tobytes() if vectors else None
    t0 = time.time()
    levels_per_tenant = {}
    for ti in range(tenants):
        uid = f"t{ti}"
        conn.execute("INSERT OR IGNORE INTO users(uid) VALUES (?)", (uid,))
        n0 = N // tenants
        levels = [[f"s{ti}_{i}" for i in range(n0)]]
        rows = [(uid, nid, "source", "ACTIVE", texts[(ti * n0 + i) % len(texts)], vec,
                 len(texts[(ti * n0 + i) % len(texts)]), float(i), 0, None) for i, nid in enumerate(levels[0])]
        conn.executemany("INSERT INTO nodes(uid,id,kind,state,payload,vector,nbytes,created,topo,expr_group) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        for lvl in range(1, L + 1):
            n = max(1, int(n0 * r ** lvl))
            below = levels[-1]
            ids = [f"d{ti}_{lvl}_{i}" for i in range(n)]
            nrows, srows, erows = [], [], []
            for i, nid in enumerate(ids):
                centre = int(i / n * len(below))
                g = 1 + int(nrng.poisson(a))
                txt = texts[(hash(nid) & 0xffffff) % len(texts)]
                nrows.append((uid, nid, "summary" if lvl > 1 else "fact", "ACTIVE", txt, vec, len(txt), float(i), lvl, 0))
                for gid in range(g):
                    lo = max(0, centre - window) if gid == 0 else rng.randrange(len(below))
                    pool = below[lo:lo + 2 * window] or below
                    ps = rng.sample(pool, min(f, len(pool)))
                    for p in ps:
                        srows.append((uid, nid, gid, p, 0 if lvl > 1 else None))
                    erows.append((uid, nid, gid, txt if gid == 0 else txt[::-1], vec, 0))
            conn.executemany("INSERT INTO nodes(uid,id,kind,state,payload,vector,nbytes,created,topo,expr_group) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?)", nrows)
            conn.executemany("INSERT OR IGNORE INTO supports(uid,child,group_id,parent,parent_expr) VALUES (?,?,?,?,?)", srows)
            conn.executemany("INSERT INTO expressions(uid,node_id,group_id,text,vector,dead) VALUES (?,?,?,?,?,?)", erows)
            levels.append(ids)
        levels_per_tenant[uid] = levels
    conn.commit()
    n_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    n_sup = conn.execute("SELECT COUNT(*) FROM supports").fetchone()[0]
    st.close()
    return levels_per_tenant, n_nodes, n_sup, time.time() - t0


def exp_a(args, texts):
    rows = []
    shapes = []
    for L in (2, 4, 6):
        for f in (2, 4, 8):
            for a in (0.0, 0.5, 1.5):
                shapes.append((L, f, a))
    for (L, f, a) in shapes:
        db = f"/tmp/scale2/a_{L}_{f}_{a}.db"
        for p in Path(db).parent.glob(Path(db).name + "*"):
            p.unlink()
        levels, n_nodes, n_sup, bt = build(db, texts, args.a_nodes, L, f, a, 1, args.seed)
        st = Store(db)
        rng = random.Random(args.seed)
        src = levels["t0"][0]
        for k in (1, 5, 25):
            for rep in range(args.reps):
                tg = rng.sample(src, k)
                res = {}
                for algo in rng.sample(["counter", "reference"], 2):
                    conn = st.conn
                    conn.execute("BEGIN")
                    t0 = time.perf_counter()
                    if algo == "counter":
                        cr = prov.closure(conn, "t0", tg)
                    else:
                        cr = prov.closure_reference(conn, "t0", tg)
                    dt = (time.perf_counter() - t0) * 1000
                    conn.execute("ROLLBACK")
                    res[algo] = (dt, len(cr.changed), len(cr.broken), cr.memberships_scanned)
                assert res["counter"][1] == res["reference"][1], "closure mismatch"
                rows.append({"L": L, "f": f, "a": a, "nodes": n_nodes, "supports": n_sup, "k": k, "rep": rep,
                             "changed": res["counter"][1], "broken": res["counter"][2],
                             "scanned_counter": res["counter"][3], "scanned_reference": res["reference"][3],
                             "ms_counter": res["counter"][0], "ms_reference": res["reference"][0]})
        st.close()
        last = [r for r in rows if (r["L"], r["f"], r["a"]) == (L, f, a)]
        print(L, f, a, n_nodes, "changed~", statistics.median(r["changed"] for r in last),
              "counter ms", round(statistics.median(r["ms_counter"] for r in last), 2),
              "ref ms", round(statistics.median(r["ms_reference"] for r in last), 2), flush=True)
        for p in Path(db).parent.glob(Path(db).name + "*"):
            p.unlink()
    with open(OUT / "closure_algos.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")


def dbstat(db):
    c = sqlite3.connect(db)
    out = {name: int(sz) for name, sz in c.execute("SELECT name, SUM(pgsize) FROM dbstat GROUP BY name")}
    c.close()
    return out


def exp_b(args, texts):
    res = []
    for N in args.b_sizes:
        for tenants in (1, 16):
            db = f"/tmp/scale2/b_{N}_{tenants}.db"
            for p in Path(db).parent.glob(Path(db).name + "*"):
                p.unlink()
            levels, n_nodes, n_sup, bt = build(db, texts, N, 3, 4, 0.5, tenants, args.seed, vectors=True)
            s = eval_settings(db, journal_path=f"/tmp/scale2/b_{N}_{tenants}.journal")
            rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            m = ClearMemory(s, recover=False)
            rng = random.Random(args.seed)
            commits, cleanups, changed = [], [], []
            for k in range(args.b_ops):
                uid = f"t{rng.randrange(tenants)}"
                tg = rng.sample(levels[uid][0], 5)
                r = m.revoke(uid, tg, f"op{k}", cleanup=True)
                commits.append(r["commit_ms"])
                cleanups.append(r.get("cleanup_ms") or 0.0)
                changed.append(r["n_targets"] + r["n_closure"])
            m.close()
            stat = dbstat(db)
            total = sum(stat.values())
            groups = {"nodes(payload+vectors+state)": sum(v for k, v in stat.items() if k == "nodes" or k.startswith("sqlite_autoindex_nodes")),
                      "node indexes": sum(v for k, v in stat.items() if k in ("active_idx", "kind_idx", "scope_idx", "event_idx")),
                      "provenance (supports+expressions)": sum(v for k, v in stat.items() if k.startswith("supports") or k == "parent_idx" or k.startswith("expressions") or k.startswith("sqlite_autoindex_supports") or k.startswith("sqlite_autoindex_expressions")),
                      "revocation (rules+jobs+ops+events)": sum(v for k, v in stat.items() if any(k.startswith(x) or k.startswith("sqlite_autoindex_" + x) for x in ("revocations", "jobs", "operations", "events")))}
            rec = {"N_sources": N, "tenants": tenants, "nodes": n_nodes, "supports": n_sup, "build_s": bt,
                   "commit_ms_p50": float(np.percentile(commits, 50)), "commit_ms_p95": float(np.percentile(commits, 95)),
                   "cleanup_ms_p50": float(np.percentile(cleanups, 50)), "cleanup_ms_p95": float(np.percentile(cleanups, 95)),
                   "closure_p50": float(np.percentile(changed, 50)), "db_bytes": total, "bytes_per_node": total / n_nodes,
                   "breakdown_bytes_per_node": {k: v / n_nodes for k, v in groups.items()},
                   "journal_bytes": os.path.getsize(s.journal_path) if os.path.exists(s.journal_path) else 0,
                   "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "rss_before_open_mb": rss0 / 1024}
            res.append(rec)
            print(json.dumps(rec), flush=True)
            write_json(OUT / "end_to_end.json", res)
            for p in Path(db).parent.glob(Path(db).name + "*"):
                p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ab")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--a-nodes", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--b-sizes", type=int, nargs="+", default=[53334, 160000, 533334])
    ap.add_argument("--b-ops", type=int, default=50)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    Path("/tmp/scale2").mkdir(exist_ok=True)
    texts = lme_texts()
    if "a" in args.parts:
        exp_a(args, texts)
    if "b" in args.parts:
        exp_b(args, texts)


if __name__ == "__main__":
    main()
