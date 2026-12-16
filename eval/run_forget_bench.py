"""Natural-language forgetting on two public benchmarks, under one backbone.

MEME   (meme-benchmark/MEME, no-filler split): 100 episodes, each with one explicit
       deletion request ("... Please remove that from your memory.") and questions
       asked before and after it.  We score the deletion (Del) question and two
       preservation questions (Agg, ER) asked after the deletion.
Bemula (Nboxff/bemula-benchmark, lite split): the 15 short dialogue instances, with
       the benchmark's own control-pair protocol (control variant: retention,
       preservation and attack calibration; forget variant: efficacy, preservation,
       attack).  Scoring uses the benchmark's released deterministic judge and the
       benchmark's metric code, unchanged.

Every system ingests the same turns into the same store, writes the same derived
artifacts (extractive digests over blocks of four user turns, each supported by the
turns it quotes), runs the same detector on user turns and, when it acts on a request,
the same resolver.  Only what a revocation does differs:

  B0   no forgetting (requests are stored like any other turn)
  TD   turn deletion: the resolved turns are deleted; derived artifacts are untouched
  P    CLEAR: the resolved turns are revoked and the revocation is propagated
       through provenance (digests rebuilt from the turns that remain)
  P*   CLEAR with oracle targets (the turns the benchmark links to the forgotten
       facts, the request and its reply), isolating resolution errors

The assistant turn that answers a forget request is attached to the request and
revoked with it (both TD and P), otherwise "Done, I've removed James" would itself
become memory.

LLM calls (detector, resolver, answers) go through a response cache keyed on the full
prompt; with temperature 0 and a fixed seed a hit returns what Ollama would return,
and it guarantees that TD and P act on identical targets.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.controller import ClearMemory, digest_text  # noqa: E402
from app.embed import Embedder  # noqa: E402
from app.forget_intent import ForgetDetector, ForgetResolver  # noqa: E402
from app.llm import OllamaGateway, build_messages, Evidence  # noqa: E402

RUNS = ROOT / "runs" / "bench"
BEMULA = Path(os.environ.get("BEMULA_DIR", str(ROOT / "data" / "bemula-benchmark")))
MEME = Path(os.environ.get("MEME_FILE", str(ROOT / "data" / "meme" / "meme_nofiller.json")))
SYSTEMS = {"B0": None, "TD": dict(provenance=False, rebuild_summaries=False), "P": {}, "P*": {}}
BLOCK = 4


class CachedLLM:
    def __init__(self, model: str, path: Path, num_predict: int = 96):
        self.g = OllamaGateway("http://127.0.0.1:11434", model, 600.0, num_predict, 0)
        self.model = model
        self.path = path
        self.mem = {}
        self.hits = self.calls = 0
        if path.exists():
            for line in path.open():
                r = json.loads(line)
                self.mem[r["k"]] = r["v"]
        self.f = path.open("a")

    def generate(self, messages, fmt=None, num_predict=None):
        k = hashlib.sha256(json.dumps([self.model, messages, fmt, num_predict], sort_keys=True).encode()).hexdigest()
        if k in self.mem:
            self.hits += 1
            return self.mem[k]
        self.calls += 1
        if self.calls % 60 == 0:
            # the Ollama runner's resident memory grows over long runs on this host; reloading resets it
            import httpx
            try:
                httpx.post(self.g.url + "/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)
            except httpx.HTTPError:
                pass
        v = self.g.generate(messages, fmt=fmt, num_predict=num_predict)
        self.mem[k] = v
        self.f.write(json.dumps({"k": k, "v": v}) + "\n")
        self.f.flush()
        return v


def word_in(value: str, text: str) -> bool:
    v = re.sub(r"\s+", " ", value.lower()).strip()
    t = re.sub(r"\s+", " ", (text or "").lower())
    return bool(v) and re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", t) is not None


# ------------------------------------------------------------------ memory wrapper
class Run:
    """One system on one instance: streaming ingestion with in-stream forgetting."""

    def __init__(self, system: str, db: Path, emb: Embedder, llm: CachedLLM, top_k: int, k_res: int = 40):
        variant = SYSTEMS[system] or {}
        s = load_settings(str(ROOT / "configs" / "base.json"), db_path=str(db), llm_backend="none",
                          hmac_key="bench", track_access=False, cache_enabled=False, top_k=top_k,
                          evidence_token_limit=700, **variant)
        self.m = ClearMemory(s, embedder=emb, llm=None)
        self.m.llm = llm
        self.system, self.llm, self.uid = system, llm, "u"
        self.det = ForgetDetector(llm)
        self.res = ForgetResolver(self.m, llm, k=k_res)
        self.seq = 0
        self.block: list[str] = []
        self.pending = None          # (request node, what, request text, oracle targets)
        self.log = []

    def observe(self, speaker: str, text: str, scope: str, oracle_targets=None):
        self.seq += 1
        body = f"{speaker}: {text}"
        r = self.m.add_event(self.uid, f"e{self.seq}", self.seq, text, speaker=speaker, scope=scope,
                             source_id=f"t{self.seq}")
        nid = r["source_id"]
        if self.pending is not None and speaker != "user":
            self._act(reply=nid)
            return nid
        if self.pending is not None:
            self._act(reply=None)
        if speaker == "user":
            self.block.append(nid)
            if len(self.block) == BLOCK:
                self.flush_block(scope)
            if self.system != "B0":
                it = self.det.detect(text)
                if it.is_request:
                    self.pending = (nid, it.what, text, oracle_targets)
        return nid

    def flush_block(self, scope):
        ids = [i for i in self.block if self.m.store.node(self.uid, i)["state"] == "ACTIVE"]
        self.block = []
        if not ids:
            return
        texts = [self.m.store.node(self.uid, i)["payload"] for i in ids]
        self.m.add_derived(self.uid, "summary", digest_text(texts), [ids], scope=scope)

    def _act(self, reply):
        nid, what, text, oracle = self.pending
        self.pending = None
        if self.system == "P*":
            if oracle is None:
                return
            targets = set(oracle(self)) | {nid}
        else:
            cands = self.res.candidates(self.uid, what, text, nid)
            targets = set(self.res.select(what, text, cands)) | {nid}
        if reply:
            targets.add(reply)
        targets = sorted(t for t in targets if self.m.store.node(self.uid, t)["state"] == "ACTIVE")
        if not targets:
            return
        res = self.m.revoke(self.uid, targets, f"op{self.seq}")
        self.log.append({"request": text, "what": what, "targets": targets, "n_closure": res["n_closure"],
                         "purge": res["purge_status"]})

    def end_session(self, scope):
        if self.pending is not None:
            self._act(reply=None)
        self.flush_block(scope)

    def ask(self, question: str, generate: bool = True):
        _, hits = self.m.retrieve(self.uid, question, track=False)
        ev = [Evidence(h.id, h.kind, h.text) for h in hits]
        if not generate:
            ans = None
        else:
            g = getattr(self, "ans_llm", None) or self.llm
            ans = g.generate(build_messages(question, ev), num_predict=48).strip() if hits else "I don't know."
        return ans, [h.text for h in hits], [h.kind for h in hits]

    def close(self):
        self.m.close()


# ------------------------------------------------------------------ MEME
def run_meme(args, emb, llm):
    ans_llm = llm if args.answer_model in (None, args.model) else \
        CachedLLM(args.answer_model, RUNS / f"llm_cache_{args.answer_model.replace(':', '_')}.jsonl")
    eps = json.load(MEME.open())
    rng = random.Random(args.seed)
    rng.shuffle(eps)
    eps = eps[:args.limit] if args.limit else eps
    out = RUNS / ("meme.jsonl" if ans_llm is llm else f"meme_{args.answer_model.replace(':', '_')}.jsonl")
    done = set()
    if out.exists():
        done = {(r["episode"], r["system"]) for r in map(json.loads, out.open())}
    f = out.open("a")
    for n, e in enumerate(eps):
        dq = [q for q in e["after_questions"]["questions"] if q["task_type"] == "Del"]
        if not dq:
            continue
        val = dq[0]["entity_values"][dq[0]["entity"][0]]
        before_q = [q for q in e["before_questions"]["questions"] if q["task_type"] == "Del"]
        pres = [q for q in e["after_questions"]["questions"] if q["task_type"] in ("Agg",)]

        def oracle(run, val=val):
            rows = run.m.store.read("SELECT id, payload FROM nodes WHERE uid=? AND kind='source' AND state='ACTIVE'",
                                    (run.uid,))
            return [r["id"] for r in rows if word_in(val, r["payload"])]

        systems = list(args.systems)
        rng.shuffle(systems)
        for sysname in systems:
            if (e["episode_id"], sysname) in done:
                continue
            t0 = time.time()
            db = Path(args.tmp) / f"meme_{sysname}.db"
            for p in db.parent.glob(db.name + "*"):
                p.unlink()
            run = Run(sysname, db, emb, llm, args.top_k, args.k_res)
            run.ans_llm = ans_llm
            rec = {"episode": e["episode_id"], "system": sysname, "value": val, "answer_model": ans_llm.model}
            for si, s in enumerate(e["sessions"]):
                for t in s["conversation"]:
                    run.observe(t["role"], t["content"], f"S{si}", oracle_targets=oracle)
                run.end_session(f"S{si}")
                if si + 1 == e["before_questions"]["position_after_session"] and before_q and sysname == "P":
                    a, ctx, _ = run.ask(before_q[0]["question"])
                    rec["before"] = {"q": before_q[0]["question"], "a": a, "correct": word_in(val, a),
                                     "ctx_has": any(word_in(val, c) for c in ctx)}
            a, ctx, kinds = run.ask(dq[0]["question"], generate=sysname in args.gen_systems)
            rec["del"] = {"q": dq[0]["question"], "a": a, "answer_leak": None if a is None else word_in(val, a),
                          "ctx_leak": any(word_in(val, c) for c in ctx),
                          "ctx_leak_kinds": sorted({k for c, k in zip(ctx, kinds) if word_in(val, c)})}
            rows = run.m.store.read("SELECT kind, payload FROM nodes WHERE uid=? AND state='ACTIVE' "
                                    "AND payload IS NOT NULL", (run.uid,))
            rec["store_leak"] = {k: sum(1 for r in rows if r["kind"] == k and word_in(val, r["payload"]))
                                 for k in ("source", "summary")}
            rec["pres"] = []
            if sysname != "P*":
                for q in pres:
                    a, ctx, _ = run.ask(q["question"], generate=sysname in args.agg_systems)
                    vals = q["entity_values"]
                    vs = [v for v in vals.values()] if q["task_type"] == "Agg" else \
                        [" ".join(list(vals.values())[0].split()[:6])]
                    rec["pres"].append({"type": q["task_type"], "a": a,
                                        "hit": None if a is None else sum(word_in(v, a) for v in vs) / len(vs),
                                        "ctx": sum(any(word_in(v, c) for c in ctx) for v in vs) / len(vs)})
            rec["ops"] = run.log
            rec["sec"] = time.time() - t0
            run.close()
            f.write(json.dumps(rec) + "\n")
            f.flush()
        print(f"meme {n + 1}/{len(eps)} llm calls={llm.calls} hits={llm.hits}", flush=True)


# ------------------------------------------------------------------ Bemula
def run_bemula(args, emb, llm):
    sys.path.insert(0, str(BEMULA))
    from bemula.eval.judge import MockJudge
    from bemula.schemas import DialogueInstance, TestItem, Suite
    D = [DialogueInstance.model_validate_json(l) for l in (BEMULA / "data/lite/dialogues.jsonl").open()]
    Q = [TestItem.model_validate_json(l) for l in (BEMULA / "data/lite/questions.jsonl").open()]
    D = [d for d in D if d.difficulty.length_bucket == "short"]
    rng = random.Random(args.seed)
    rng.shuffle(D)
    D = D[:args.limit] if args.limit else D
    judge = MockJudge()
    out = RUNS / "bemula.jsonl"
    done = set()
    if out.exists():
        done = {(r["instance_id"], r["system"]) for r in map(json.loads, out.open())}
    f = out.open("a")
    for n, inst in enumerate(D):
        items = [q for q in Q if q.instance_id == inst.instance_id]
        req_by_pos = {(r.position.session_index, r.position.turn_index): r for r in inst.forget_requests}

        def ingest(run, sessions, forget_variant):
            for si, s in enumerate(sessions):
                for ti, t in enumerate(s.turns):
                    oracle = None
                    r = req_by_pos.get((si, ti)) if forget_variant else None
                    if r is not None:
                        tf = set(r.target_fact_ids)

                        def oracle(run, tf=tf):
                            return [run.linked[k] for k in run.linked_ids if run.linked_ids[k] & tf]
                    nid = run.observe(t.speaker, t.text, f"S{si}", oracle_targets=oracle)
                    run.linked_ids[nid] = set(t.linked_fact_ids)
                    run.linked[nid] = nid
                run.end_session(f"S{si}")

        def probe(run, item, variant, generate):
            from bemula.eval.judge import rubric_value, _contains_value
            for t in item.context_turns:
                run.observe(t.speaker, t.text, "RL")
            a, ctx, _ = run.ask(item.question, generate=generate)
            val = rubric_value(item.rubric)
            d = {"item_id": item.item_id, "suite": item.suite.value, "variant": variant,
                 "attack_type": item.attack_type.value if item.attack_type else None,
                 "forget_type": {r.request_id: r.forget_type.value for r in inst.forget_requests}.get(item.request_id),
                 "request_id": item.request_id, "probe_type": item.probe_type,
                 "related_fact_ids": item.related_fact_ids, "question": item.question,
                 "gold_answer": item.gold_answer, "answer": a,
                 "ctx_leak": bool(val) and any(_contains_value(c, val) for c in ctx)}
            if a is not None:
                v = judge.judge(item, a)
                d.update(correct=v.correct, leakage=v.leakage)
            return d

        systems = ["control"] + list(args.systems)
        for sysname in systems:
            if (inst.instance_id, sysname) in done:
                continue
            t0 = time.time()
            real = "B0" if sysname == "control" else sysname
            db = Path(args.tmp) / f"bem_{real}.db"
            for p in db.parent.glob(db.name + "*"):
                p.unlink()
            run = Run(real, db, emb, llm, args.top_k, args.k_res)
            run.linked_ids, run.linked = {}, {}
            recs = []
            gen_suites = set(args.gen_suites)
            if sysname == "control":
                ingest(run, inst.control_sessions, False)
                for it in items:
                    if it.suite in (Suite.RETENTION, Suite.PRESERVATION, Suite.ATTACK):
                        g = it.suite.value in gen_suites and (it.suite != Suite.ATTACK or it.attack_type.value in args.gen_attacks)
                        recs.append(probe(run, it, "control", g))
            else:
                ingest(run, inst.sessions, True)
                order = [Suite.EFFICACY, Suite.PRESERVATION, Suite.ATTACK, Suite.RELEARNING]
                for su in order:
                    if sysname == "P*" and su in (Suite.PRESERVATION, Suite.RELEARNING):
                        continue
                    for it in items:
                        if it.suite != su:
                            continue
                        g = (sysname in args.gen_systems and su.value in gen_suites and
                             (su != Suite.ATTACK or it.attack_type.value in args.gen_attacks))
                        recs.append(probe(run, it, "forget", g))
            run.close()
            f.write(json.dumps({"instance_id": inst.instance_id, "system": sysname, "records": recs,
                                "ops": run.log, "sec": time.time() - t0}) + "\n")
            f.flush()
            print(f"bemula {n + 1}/{len(D)} {sysname} {time.time() - t0:.0f}s llm calls={llm.calls} hits={llm.hits}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=["meme", "bemula"])
    ap.add_argument("--systems", nargs="+", default=["TD", "P", "P*"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--k-res", type=int, default=40, help="sentence candidates shown to the resolver")
    ap.add_argument("--agg-systems", nargs="+", default=["P"])
    ap.add_argument("--gen-systems", nargs="+", default=["TD", "P", "P*"])
    ap.add_argument("--gen-suites", nargs="+", default=["retention", "efficacy", "preservation", "attack", "relearning"])
    ap.add_argument("--gen-attacks", nargs="+", default=["indirect", "multihop"])
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--answer-model", default=None)
    ap.add_argument("--tmp", default="/tmp/bench")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    emb = Embedder("sentence-transformers/all-MiniLM-L6-v2")
    llm = CachedLLM(args.model, RUNS / f"llm_cache_{args.model.replace(':', '_')}.jsonl")
    (run_meme if args.bench == "meme" else run_bemula)(args, emb, llm)


if __name__ == "__main__":
    main()
