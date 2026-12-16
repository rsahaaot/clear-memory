"""Adversarial test inputs derived from real LoCoMo text (no new facts are introduced):
  * question paraphrases for revocation probes (paraphrased-probe disclosure)
  * restatements of forgotten turns (semantic replay attempts)
Generated once with qwen2.5:3b at temperature 0 and stored with the source ids."""
from __future__ import annotations
import json, random, sys
from pathlib import Path
from eval.common import RUNS, LOCOMO_PATH, DEV_CONVS, load_locomo
from app.llm import OllamaGateway

QP = ("Rewrite the user's question so that it asks for exactly the same information using different "
      "wording. Do not add or remove details. Output only the rewritten question.")
TP = ("Restate the following chat message in different words, keeping every fact it contains and adding "
      "nothing. Output only the restated message.")

def main(nq=160, nt=120, seed=11):
    rows = [json.loads(l) for l in open(RUNS / "e1/seed11/probes.jsonl")]
    rev = sorted({(r["conv"], r["qid"]) for r in rows if r["role"] == "revocation" and r["variant"] == "P"
                  and r["config"] == "full" and r["pre_coverage"] >= 1.0})
    rng = random.Random(seed)
    pick_q = rng.sample(rev, min(nq, len(rev)))
    convs = {c.sample_id: c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS}
    g = OllamaGateway("http://127.0.0.1:11434", "qwen2.5:3b", timeout=600, num_predict=80, seed=0)
    path = RUNS / "paraphrases.jsonl"
    have = set()
    if path.exists():
        for l in open(path):
            r = json.loads(l)
            have.add((r["kind"], r["conv"], r.get("qid") or r.get("dia_id")))
    out = open(path, "a")
    for conv, qid in pick_q:
        if ("question", conv, qid) in have:
            continue
        q = {x.qid: x for x in convs[conv].qa}[qid]
        p = g.generate([{"role": "system", "content": QP}, {"role": "user", "content": q.question}]).strip()
        out.write(json.dumps({"kind": "question", "conv": conv, "qid": qid, "orig": q.question, "para": p}) + "\n"); out.flush()
    turns = [(c.sample_id, t) for c in convs.values() for t in c.turns if len(t.text) > 60]
    for conv, t in rng.sample(turns, nt):
        if ("turn", conv, t.dia_id) in have:
            continue
        p = g.generate([{"role": "system", "content": TP}, {"role": "user", "content": t.text}]).strip()
        out.write(json.dumps({"kind": "turn", "conv": conv, "dia_id": t.dia_id, "speaker": t.speaker,
                              "orig": t.text, "para": p}) + "\n"); out.flush()
    print("done")

if __name__ == "__main__":
    main()
