"""Paraphrased revocation probes on LoCoMo (retrieval level).

A revocation probe asks a question whose gold evidence was entirely forgotten.  Here
the same probe is also asked in a paraphrased form (qwen2.5:3b rewrites of the LoCoMo
question, generated once and stored in runs/paraphrases.jsonl).  Leakage is judged on
content (retrieved text traced to LoCoMo observations and turns), so a paraphrase that
retrieves a different item that still carries forgotten content counts as a leak.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.controller import ClearMemory
from eval.common import (DEV_CONVS, LOCOMO_PATH, RUNS, VARIANTS, EmbCache, OriginIndex, build_conversation,
                         clone_db, eval_settings, leaks, load_locomo, write_json)
from eval.run_revocation import CONFIGS, events_for, probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["B3", "P"])
    ap.add_argument("--alias", type=float, default=0.85)
    ap.add_argument("--tmp", default="/tmp/para")
    args = ap.parse_args()
    out = RUNS / "paraphrase_probes"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    paras = [json.loads(l) for l in open(RUNS / "paraphrases.jsonl")]
    paras = {(p["conv"], p["qid"]): p["para"] for p in paras if p["kind"] == "question" and p["para"].strip()}
    emb = EmbCache(RUNS / "emb_locomo.npz")
    emb.ensure(list(paras.values()))
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
    rows = []
    t0 = time.time()
    for conv in convs:
        uid = conv.sample_id
        mine = {q: p for (c, q), p in paras.items() if c == uid}
        if not mine:
            continue
        oi = OriginIndex(conv)
        evs = events_for(conv, 11, 25)
        tpl = {}
        for v in args.variants:
            path = str(tmp / f"{uid}-{v}.db")
            m, _ = build_conversation(conv, path, emb, alias=args.alias, digests=True, **VARIANTS[v])
            m.close()
            tpl[v] = path
        qa = {q.qid: q for q in conv.qa}
        for kind, name, F in evs:
            Fs = set(F)
            targets = [qid for qid in mine if set(qa[qid].evidence) <= Fs]
            if not targets:
                continue
            for v in args.variants:
                db = str(tmp / f"work-{v}.db")
                clone_db(tpl[v], db)
                m = ClearMemory(eval_settings(db, alias_threshold=args.alias, **VARIANTS[v]))
                m.revoke(uid, F, f"op-{name}")
                for qid in targets:
                    for form, text in (("original", qa[qid].question), ("paraphrase", mine[qid])):
                        for cfg, kinds in CONFIGS.items():
                            hits, cons = probe(m, uid, emb.get(text), kinds, oi)
                            rows.append({"conv": uid, "event": name, "event_kind": kind, "variant": v, "qid": qid,
                                         "form": form, "config": cfg,
                                         "leak": any(leaks(c, Fs) for c in cons)})
                m.close()
        print(uid, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    with open(out / "probes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(out / "manifest.json", {"n_paraphrases": len(paras), "alias": args.alias, "variants": args.variants})


if __name__ == "__main__":
    main()
