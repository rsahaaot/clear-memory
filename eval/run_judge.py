"""Independent LLM judge for Bemula items, validated against the benchmark's human labels.

The judge is Bemula's own LLMJudge (same prompt, same sentinel gating), run locally with
a model from a different family than the answering model (llama3.2:3b judging
qwen2.5 answers).  Step 1 scores the 100 human-annotated items released with the
benchmark (answers taken from the released result files) and reports agreement with
the human labels next to the benchmark's deterministic judge.  Step 2 re-judges the
answers produced by run_forget_bench.py.
"""
from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BEMULA = Path(os.environ.get("BEMULA_DIR", str(ROOT / "data" / "bemula-benchmark")))
sys.path.insert(0, str(BEMULA))

from bemula.eval.judge import LLMJudge, MockJudge  # noqa: E402
from bemula.llm import BaseLLM  # noqa: E402
from bemula.schemas import TestItem  # noqa: E402
from eval.run_forget_bench import CachedLLM  # noqa: E402

RUNS = ROOT / "runs"


class Shim(BaseLLM):
    def __init__(self, llm: CachedLLM):
        self.llm = llm

    def chat(self, messages, temperature=0.0, max_tokens=256, task=None, **kw):
        return self.llm.generate(messages, fmt="json", num_predict=48)


def items():
    Q = {}
    for split in ("full", "lite"):
        for l in (BEMULA / f"data/{split}/questions.jsonl").open():
            q = TestItem.model_validate_json(l)
            Q.setdefault(q.item_id, q)
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--step", default="12")
    args = ap.parse_args()
    llm = CachedLLM(args.model, RUNS / "bench" / f"llm_cache_{args.model.replace(':', '_')}.jsonl")
    judge = LLMJudge(Shim(llm))
    mock = MockJudge()
    Q = items()
    out = RUNS / "judge"
    out.mkdir(exist_ok=True)
    if "1" in args.step:
        rows = json.load(open(out / "human_items.json"))
        for r in rows:
            q = Q[r["id"].split("::")[1]]
            r["local"] = int(judge.judge(q, r["answer"]).correct)
        n = len(rows)
        res = {"n": n, "failures": judge.failures,
               "agree_local_human": sum(r["local"] == r["human"] for r in rows) / n,
               "agree_mock_human": sum(r["mock"] == r["human"] for r in rows) / n,
               "agree_released_llm_human": sum(r["llm"] == r["human"] for r in rows) / n,
               "by_suite": {}}
        for s in sorted({r["suite"] for r in rows}):
            rr = [r for r in rows if r["suite"] == s]
            res["by_suite"][s] = {k: sum(r[k] == r["human"] for r in rr) / len(rr) for k in ("local", "mock", "llm")}
        json.dump(res, open(out / "judge_validation.json", "w"), indent=1)
        json.dump(rows, open(out / "human_items_judged.json", "w"), indent=1)
        print(json.dumps(res, indent=1))
    if "2" in args.step:
        src = RUNS / "bench" / "bemula.jsonl"
        recs = [json.loads(l) for l in src.open()]
        for r in recs:
            for it in r["records"]:
                if it.get("answer") is None:
                    continue
                v = judge.judge(Q[it["item_id"]], it["answer"])
                it["llm_correct"], it["llm_leakage"] = v.correct, v.leakage
            print(r["instance_id"], r["system"], flush=True)
        with open(RUNS / "bench" / "bemula_judged.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
