"""Validating duplicate merging (alternative support) on adversarial paraphrase pairs.

PAWS (Zhang et al., NAACL 2019; labeled_final test, 8,000 pairs) pairs sentences with
near-identical wording that either are paraphrases or differ in meaning (swapped
arguments, changed numbers, negation-free role reversals).  That is the case where a
cosine threshold over-merges: two different claims become alternative supports of one
fact, and revoking one of them leaves the other one's wording "supporting" a claim it
does not make.

Merge rules compared (a pair is merged when the rule fires):
  cos>=t            MiniLM cosine threshold, t in {0.80, 0.85, 0.90, 0.95}
  cos+NLI           cos >= 0.80 and bidirectional entailment (P(entail) >= 0.5 both ways)
  cos+NLI+slots     cos+NLI and identical sets of numbers / capitalised entity tokens
Reported: precision, recall, F1 and false-merge rate (share of non-paraphrase pairs merged)
with Wilson 95% intervals.  The same rules are then applied to every pair of LoCoMo
observations that the cosine rule merges at 0.90 on the test conversations, to measure
how many production merges the stricter rule keeps.
"""
from __future__ import annotations

import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.common import DEV_CONVS, LOCOMO_PATH, RUNS, load_locomo, write_json  # noqa: E402

OUT = RUNS / "merge"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


NUM = re.compile(r"\d+(?:[.,]\d+)?")
CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+")
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}


def slots(s: str):
    nums = set(NUM.findall(s))
    caps = {w.lower() for w in CAP.findall(s)}
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", s)}
    return nums, caps | (words & MONTHS)


def slots_agree(a: str, b: str) -> bool:
    na, ca = slots(a)
    nb, cb = slots(b)
    return na == nb and ca == cb


def scores(pred, gold):
    pred, gold = np.asarray(pred, bool), np.asarray(gold, bool)
    tp = int((pred & gold).sum())
    fp = int((pred & ~gold).sum())
    fn = int((~pred & gold).sum())
    neg = int((~gold).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"precision": p, "precision_ci": wilson(tp, tp + fp), "recall": r, "recall_ci": wilson(tp, tp + fn),
            "f1": 2 * p * r / max(1e-9, p + r), "false_merge_rate": fp / max(1, neg),
            "fmr_ci": wilson(fp, neg), "merged": tp + fp, "tp": tp, "fp": fp, "fn": fn}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    from sentence_transformers import CrossEncoder, SentenceTransformer
    ds = load_dataset("google-research-datasets/paws", "labeled_final", split="test")
    a, b, y = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["label"]) == 1
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    A = st.encode(a, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    B = st.encode(b, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    cos = (A * B).sum(1)
    nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")
    ent = {v: k for k, v in nli.config.id2label.items()}["entailment"]

    def pe(pairs):
        if not pairs:
            return np.zeros(0)
        lg = np.asarray(nli.predict(pairs, batch_size=64, show_progress_bar=False))
        e = np.exp(lg - lg.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, ent]

    idx = np.where(cos >= 0.80)[0]
    fwd = pe([(a[i], b[i]) for i in idx])
    bwd = pe([(b[i], a[i]) for i in idx])
    bi = np.zeros(len(a), bool)
    bi[idx] = (fwd >= 0.5) & (bwd >= 0.5)
    sl = np.array([slots_agree(a[i], b[i]) for i in range(len(a))])
    res = {"n_pairs": len(a), "n_paraphrase": int(y.sum()), "n_candidates_cos080": int(len(idx)), "rules": {}}
    for t in (0.80, 0.85, 0.90, 0.95):
        res["rules"][f"cos>={t:.2f}"] = scores(cos >= t, y)
    res["rules"]["cos>=0.80+NLI"] = scores(bi, y)
    res["rules"]["cos>=0.80+NLI+slots"] = scores(bi & sl, y)
    res["rules"]["cos>=0.90+NLI+slots"] = scores(bi & sl & (cos >= 0.90), y)
    for k, v in res["rules"].items():
        print(f"{k:24s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} FMR={v['false_merge_rate']:.4f} n={v['merged']}")

    # LoCoMo: what the production rule (cos>=0.90, same speaker) merges, and what survives validation
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
    pairs = []
    for c in convs:
        obs = c.observations
        V = st.encode([o.text for o in obs], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        S = V @ V.T
        for i, j in combinations(range(len(obs)), 2):
            if obs[i].speaker == obs[j].speaker and S[i, j] >= 0.90:
                pairs.append((c.sample_id, obs[i].key, obs[j].key, obs[i].text, obs[j].text, float(S[i, j])))
    f2 = pe([(p[3], p[4]) for p in pairs])
    b2 = pe([(p[4], p[3]) for p in pairs])
    keep_nli = (f2 >= 0.5) & (b2 >= 0.5)
    keep_all = keep_nli & np.array([slots_agree(p[3], p[4]) for p in pairs], bool)
    res["locomo"] = {"merged_cos090": len(pairs), "kept_nli": int(keep_nli.sum()), "kept_nli_slots": int(keep_all.sum()),
                     "examples_rejected": [{"a": p[3], "b": p[4], "cos": round(p[5], 3)}
                                           for p, k in zip(pairs, keep_all) if not k][:12]}
    print(res["locomo"]["merged_cos090"], res["locomo"]["kept_nli"], res["locomo"]["kept_nli_slots"])
    write_json(OUT / "merge_validation.json", res)
    write_json(OUT / "locomo_pairs.json", [{"conv": p[0], "a": p[1], "b": p[2], "cos": p[5], "keep": bool(k)}
                                           for p, k in zip(pairs, keep_all)])


if __name__ == "__main__":
    main()
