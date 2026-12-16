"""E6: end-to-end claim extraction with qwen2.5:3b on real LoCoMo turns (dev conversations).

Measures how much of the gold observation layer an automatic extractor
recovers, how often it proposes ungrounded claims (rejected by the span check)
and how often it extracts claims from turns that carry no gold observation.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from eval.common import DEV_CONVS, LOCOMO_PATH, RUNS, EmbCache, load_locomo, manifest, write_json
from app.extract import CLAIM_SCHEMA, ClaimExtractor, parse_claims
from app.llm import OllamaGateway


def run(args):
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id in DEV_CONVS]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    rng = random.Random(args.seed)
    with_obs, without = [], []
    for c in convs:
        single = {}
        for o in c.observations:
            if len(o.evidence) == 1:
                single.setdefault(o.evidence[0], []).append(o)
        for t in c.turns:
            (with_obs if t.dia_id in single else without).append((c, t, single.get(t.dia_id, [])))
    sample = rng.sample(with_obs, args.n_with) + rng.sample(without, args.n_without)
    gw = OllamaGateway("http://127.0.0.1:11434", args.model, timeout=600, seed=0)
    ex = ClaimExtractor(gw)
    rows = []
    t0 = time.time()
    for c, t, obs in sample:
        a = time.time()
        raw = gw.generate(ex.messages(t.text, t.speaker), fmt=CLAIM_SCHEMA, num_predict=512)
        dt = time.time() - a
        try:
            n_raw = len(json.loads(raw).get("claims", []))
        except Exception:
            n_raw = -1
        claims = parse_claims(raw, t.text, speaker=t.speaker)
        sims = []
        if claims and obs:
            C = emb.emb.encode([x.text() for x in claims])
            for o in obs:
                sims.append(float(np.max(C @ emb.get(o.text))))
        rows.append({"conv": c.sample_id, "dia_id": t.dia_id, "has_gold": bool(obs), "n_gold": len(obs),
                     "n_raw": n_raw, "n_grounded": len(claims), "n_review": sum(x.review for x in claims),
                     "max_sim_per_gold": sims, "seconds": dt,
                     "claims": [{"key": x.key, "value": x.value} for x in claims]})
        print(len(rows), t.dia_id, n_raw, len(claims), f"{dt:.1f}s", flush=True)
    out = RUNS / "e6"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "extraction.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(out / "manifest.json", manifest({"experiment": "E6 extraction", "model": args.model,
                                                "model_digest": gw.digest(), "seed": args.seed,
                                                "n_with": args.n_with, "n_without": args.n_without,
                                                "runtime_s": time.time() - t0}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n-with", type=int, default=60)
    ap.add_argument("--n-without", type=int, default=20)
    ap.add_argument("--model", default="qwen2.5:3b")
    run(ap.parse_args())
