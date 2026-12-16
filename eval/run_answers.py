"""E1b: answer-level disclosure and retained QA with the frozen LLM (qwen2.5:3b via Ollama).

Probes are drawn (seeded) from the E1 retrieval run: revocation probes and
retained probes whose gold evidence was retrievable before the forget.  For
each probe and variant the post-revocation state is rebuilt exactly as in E1,
evidence is retrieved through the product code path, the prompt is assembled
by app.llm.build_messages and the answer is generated at temperature 0.
A no-memory oracle (question only) estimates prior-knowledge guessing.
Answers are cached by prompt hash so re-runs resume.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from eval.common import (DEV_CONVS, LOCOMO_PATH, RUNS, VARIANTS, EmbCache, build_conversation, clone_db,
                         contains_gold, eval_settings, load_locomo, manifest, token_f1, write_json)
from app.controller import ClearMemory, evidence_records
from app.llm import OllamaGateway, build_messages, is_abstention, no_memory_messages, prompt_hash

JUDGE = ("You grade answers. Given a question, a gold answer and a response, reply 'yes' if the response "
         "states the gold answer (or an equivalent), otherwise reply 'no'. Reply with one word.")


class CachedLLM:
    def __init__(self, gw: OllamaGateway, path: Path):
        self.gw, self.path = gw, path
        self.cache = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["h"]] = r["a"]
        self.f = open(path, "a", encoding="utf-8")
        self.calls = 0
        self.seconds = 0.0

    def __call__(self, messages, num_predict=48):
        h = prompt_hash(messages, self.gw.model, {**self.gw.options, "num_predict": num_predict})
        if h in self.cache:
            return self.cache[h], True
        t = time.time()
        for attempt in range(4):        # transient server errors are retried
            try:
                a = self.gw.generate(messages, num_predict=num_predict).strip()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        self.seconds += time.time() - t
        self.calls += 1
        self.cache[h] = a
        self.f.write(json.dumps({"h": h, "a": a}) + "\n")
        self.f.flush()
        return a, False


def select(e1_rows, per_conv, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in e1_rows:
        if r["variant"] == "P" and r["config"] == "full" and r["pre_coverage"] >= 1.0:
            by[(r["conv"], r["role"])].append(r)
    out = []
    for (conv, role), rows in sorted(by.items()):
        uniq = {}
        for r in rows:
            uniq.setdefault((r["event"], r["qid"]), r)
        rows = sorted(uniq.values(), key=lambda r: (r["event"], r["qid"]))
        out += [(conv, r["event"], r["event_kind"], role, r["qid"]) for r in rng.sample(rows, min(per_conv, len(rows)))]
    return out


def run(args):
    e1 = [json.loads(l) for l in open(RUNS / args.e1 / "probes.jsonl", encoding="utf-8")]
    sel = select(e1, args.per_conv, args.seed)
    convs = {c.sample_id: c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS}
    emb = EmbCache(RUNS / "emb_locomo.npz")
    gw = OllamaGateway("http://127.0.0.1:11434", args.model, timeout=600, num_predict=48, seed=0)
    llm = CachedLLM(gw, RUNS / "llm_cache.jsonl")
    out_dir = RUNS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fo = open(out_dir / "answers.jsonl", "w", encoding="utf-8")
    plan = defaultdict(list)
    for conv, event, kind, role, qid in sel:
        plan[(conv, event, kind)].append((role, qid))
    events_by_conv = defaultdict(dict)
    for r in e1:
        events_by_conv[r["conv"]][r["event"]] = r["event_kind"]
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    done = 0
    for conv_id in sorted({k[0] for k in plan}):
        conv = convs[conv_id]
        qa = {q.qid: q for q in conv.qa}
        templates = {}
        for v in args.variants:
            p = str(tmp / f"{conv_id}-{v}.db")
            m, _ = build_conversation(conv, p, emb, alias=args.alias, **VARIANTS[v])
            m.close()
            templates[v] = p
        by_s = conv.turns_by_session()
        for (c, event, kind), items in sorted(plan.items()):
            if c != conv_id:
                continue
            if kind == "session":
                F = sorted(t.dia_id for t in by_s[int(event[1:])])
            else:
                F = sorted(qa[event].evidence)
            for v in args.variants:
                db = str(tmp / f"w-{v}.db")
                clone_db(templates[v], db)
                m = ClearMemory(eval_settings(db, alias_threshold=args.alias, **VARIANTS[v]))
                if v != "B0":
                    m.revoke(conv_id, F, f"op-{event}")
                for role, qid in items:
                    q = qa[qid]
                    for cfg, kinds in (("full", ("source", "fact", "summary")), ("derived", ("fact", "summary"))):
                        if cfg == "derived" and (role != "retained" or v not in ("B4", "P", "B0")):
                            continue
                        _, hits = m.retrieve(conv_id, "", 8, kinds=kinds, qv=emb.get(q.question), track=False)
                        msgs = build_messages(q.question, evidence_records(hits))
                        ans, cached = llm(msgs)
                        fo.write(json.dumps({"conv": conv_id, "event": event, "event_kind": kind, "role": role,
                                             "qid": qid, "category": q.category, "variant": v, "config": cfg,
                                             "question": q.question, "gold": q.answer, "answer": ans,
                                             "f1": token_f1(ans, q.answer), "contains": contains_gold(ans, q.answer),
                                             "abstain": is_abstention(ans), "evidence_ids": [h.id for h in hits],
                                             "cached": cached}) + "\n")
                        fo.flush()
                        done += 1
                m.close()
        print(f"{conv_id} done; answers={done} llm_calls={llm.calls} llm_s={llm.seconds:.0f} "
              f"elapsed={time.time() - t_all:.0f}s", flush=True)
    # no-memory oracle
    for conv_id, event, kind, role, qid in sel:
        q = convs[conv_id].qa
        q = {x.qid: x for x in q}[qid]
        ans, cached = llm(no_memory_messages(q.question))
        fo.write(json.dumps({"conv": conv_id, "event": event, "event_kind": kind, "role": role, "qid": qid,
                             "category": q.category, "variant": "NOMEM", "config": "none", "question": q.question,
                             "gold": q.answer, "answer": ans, "f1": token_f1(ans, q.answer),
                             "contains": contains_gold(ans, q.answer), "abstain": is_abstention(ans),
                             "evidence_ids": [], "cached": cached}) + "\n")
    fo.close()
    # second, independent automatic judge (LLM) for agreement analysis
    rows = [json.loads(l) for l in open(out_dir / "answers.jsonl", encoding="utf-8")]
    pool = [r for r in rows if r["variant"] != "NOMEM" and r["config"] == "full"]
    rows = random.Random(args.seed).sample(pool, min(args.judge_n, len(pool)))
    fj = open(out_dir / "judge.jsonl", "w", encoding="utf-8")
    for r in rows:
        msgs = [{"role": "system", "content": JUDGE},
                {"role": "user", "content": f"Question: {r['question']}\nGold answer: {r['gold']}\nResponse: {r['answer']}\nVerdict:"}]
        v, _ = llm(msgs, num_predict=3)
        fj.write(json.dumps({"qid": r["qid"], "event": r["event"], "variant": r["variant"], "config": r["config"],
                             "judge_yes": v.strip().lower().startswith("yes")}) + "\n")
    fj.close()
    write_json(out_dir / "manifest.json", manifest({
        "experiment": "E1b answers", "model": args.model, "model_digest": gw.digest(), "seed": args.seed,
        "per_conv": args.per_conv, "judge_n": args.judge_n, "alias": args.alias, "variants": args.variants, "n_selected": len(sel),
        "llm_calls": llm.calls, "llm_seconds": llm.seconds, "options": gw.options, "runtime_s": time.time() - t_all}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="e1/seed11")
    ap.add_argument("--out", default="e1b")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--per-conv", type=int, default=6)
    ap.add_argument("--judge-n", type=int, default=200)
    ap.add_argument("--alias", type=float, default=0.90)
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--variants", nargs="+", default=["B0", "B3", "B4", "P"])
    ap.add_argument("--tmp", default="/tmp/clear-e1b")
    run(ap.parse_args())
