"""Runtime of compaction (eviction) per policy on the LoCoMo test conversations at a 50% budget."""
import json, time, statistics
from pathlib import Path
from eval.common import DEV_CONVS, LOCOMO_PATH, RUNS, EmbCache, build_conversation, clone_db, eval_settings, load_locomo, write_json
from app.controller import ClearMemory

convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
emb = EmbCache(RUNS / "emb_locomo.npz")
tmp = Path("/tmp/compact"); tmp.mkdir(exist_ok=True)
res = {}
for conv in convs:
    m, _ = build_conversation(conv, str(tmp / "tpl.db"), emb); m.close()
    for pol in ("fifo", "lru", "utility"):
        clone_db(str(tmp / "tpl.db"), str(tmp / "w.db"))
        m = ClearMemory(eval_settings(str(tmp / "w.db")))
        total = m.stats(conv.sample_id).get("active_bytes") or m.store.read1("SELECT SUM(nbytes) FROM nodes WHERE uid=? AND state='ACTIVE'", (conv.sample_id,))[0]
        t0 = time.perf_counter(); r = m.compact(conv.sample_id, int(total * 0.5), pol); dt = (time.perf_counter() - t0) * 1000
        res.setdefault(pol, []).append({"conv": conv.sample_id, "ms": dt, "bytes": total, "evicted": r.get("n_evicted", r.get("evicted"))})
        m.close()
    print(conv.sample_id, flush=True)
summ = {p: {"median_ms": statistics.median(x["ms"] for x in v), "max_ms": max(x["ms"] for x in v)} for p, v in res.items()}
write_json(RUNS / "compact_timing.json", {"runs": res, "summary": summ}); print(summ)
