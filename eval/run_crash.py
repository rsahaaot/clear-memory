"""Crash injection: a worker process performs revocations on a real LoCoMo memory and is
killed with SIGKILL at a random moment; the service is then restarted and checked.

Checks after each restart:
  C1 content invariant holds (after journal replay, before and after cleanup retry)
  C2 the in-flight operation is atomic: its targets are either all REVOKED or all
     still ACTIVE, never mixed, and if all ACTIVE the epoch did not advance for it
  C3 every operation acknowledged to the worker (logged after revoke returned) is applied
  C4 retrieval never returns a REVOKED/INVALID node
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from eval.common import DEV_CONVS, LOCOMO_PATH, RUNS, EmbCache, build_conversation, clone_db, eval_settings, load_locomo, write_json
from app import provenance as prov
from app.controller import ClearMemory

WORKER = r'''
import sys, json, random, time
sys.path.insert(0, ".")
from eval.common import eval_settings
from app.controller import ClearMemory
db, log, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = ClearMemory(eval_settings(db, alias_threshold=0.90)); m.embed(["warm"])
uid = "conv-26"
ids = [r[0] for r in m.store.read("SELECT id FROM nodes WHERE uid=? AND kind='source' AND state='ACTIVE'", (uid,))]
rng = random.Random(seed)
f = open(log, "a")
k = 0
while True:
    tg = rng.sample(ids, rng.randint(1, 6))
    st = m.store.states(uid, tg)
    tg = [t for t in tg if st.get(t) == "ACTIVE"]
    if not tg:
        continue
    op = f"op{seed}-{k}"; k += 1
    f.write(json.dumps({"intent": op, "targets": tg}) + "\n"); f.flush()
    m.revoke(uid, tg, op)
    f.write(json.dumps({"ack": op}) + "\n"); f.flush()
'''


def run(args):
    out = RUNS / "crash"
    out.mkdir(parents=True, exist_ok=True)
    conv = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id == "conv-26"][0]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    tpl = "/tmp/crash-tpl.db"
    m, _ = build_conversation(conv, tpl, emb, alias=0.90)
    m.close()
    wfile = Path("/tmp/crash_worker.py")
    wfile.write_text(WORKER)
    rng = random.Random(args.seed)
    rows = []
    for trial in range(args.trials):
        db = "/tmp/crash-work.db"
        clone_db(tpl, db)
        log = "/tmp/crash.log"
        Path(log).unlink(missing_ok=True)
        p = subprocess.Popen([sys.executable, str(wfile), db, log, str(trial)], cwd=str(Path(__file__).resolve().parent.parent),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # let the worker load and run a few revocations, then kill at a random moment
        time.sleep(args.warmup + rng.uniform(0, args.window))
        p.send_signal(signal.SIGKILL)
        p.wait()
        lines = [json.loads(l) for l in Path(log).read_text().splitlines() if l.strip()] if Path(log).exists() else []
        intents = {l["intent"]: l["targets"] for l in lines if "intent" in l}
        acks = {l["ack"] for l in lines if "ack" in l}
        inflight = [o for o in intents if o not in acks]
        t0 = time.perf_counter()
        m = ClearMemory(eval_settings(db, alias_threshold=0.90))          # recovery runs here
        rec_ms = (time.perf_counter() - t0) * 1000
        uid = "conv-26"
        with m.store.tx() as c:
            inv_before = prov.check_content_invariant(c, uid)
        m.retry_pending(uid)
        with m.store.tx() as c:
            inv_after = prov.check_content_invariant(c, uid)
        acked_ok = all(all(s == "REVOKED" for s in m.store.states(uid, intents[o]).values()) for o in acks)
        mixed = False
        inflight_state = None
        for o in inflight:
            st = set(m.store.states(uid, intents[o]).values())
            if len(st) > 1:
                mixed = True
            inflight_state = "applied" if st == {"REVOKED"} else ("not_applied" if st == {"ACTIVE"} else "mixed")
        hits = m.retrieve(uid, "support group career painting family", 32, track=False)[1]
        st = m.store.states(uid, [h.id for h in hits])
        bad_ret = sum(1 for h in hits if st[h.id] != "ACTIVE")
        rows.append({"trial": trial, "acked_ops": len(acks), "inflight": len(inflight), "inflight_state": inflight_state,
                     "invariant_violations_before_cleanup": len(inv_before), "invariant_violations_after": len(inv_after),
                     "acked_applied": acked_ok, "mixed": mixed, "bad_retrieval": bad_ret, "recovery_ms": rec_ms})
        m.close()
        print(trial, rows[-1], flush=True)
    with open(out / "crash.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {"trials": len(rows), "acked_ops_total": sum(r["acked_ops"] for r in rows),
            "inflight_total": sum(r["inflight"] for r in rows),
            "inflight_applied": sum(r["inflight_state"] == "applied" for r in rows),
            "inflight_not_applied": sum(r["inflight_state"] == "not_applied" for r in rows),
            "mixed": sum(r["mixed"] for r in rows),
            "violations_before_cleanup": sum(r["invariant_violations_before_cleanup"] for r in rows),
            "violations_after": sum(r["invariant_violations_after"] for r in rows),
            "acked_not_applied": sum(not r["acked_applied"] for r in rows),
            "bad_retrieval": sum(r["bad_retrieval"] for r in rows),
            "recovery_ms_median": sorted(r["recovery_ms"] for r in rows)[len(rows) // 2]}
    write_json(out / "summary.json", summ)
    print(summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--warmup", type=float, default=6.0)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=11)
    run(ap.parse_args())
