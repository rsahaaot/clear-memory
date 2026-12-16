"""Automatic provenance for LoCoMo observations on the held-out conversations.

LoCoMo's observations are LLM-written facts; here their gold evidence links are hidden
and re-derived automatically from the dialogue of the session the observation was
written for (the only information an extraction pipeline would have).

Methods
  top1      most similar turn of the same speaker (MiniLM cosine)
  thresh    top1 plus every same-speaker turn within 0.05 cosine of it
  nli       candidates = top-5 same-speaker turns; keep each turn that entails the
            observation (NLI cross-encoder, P(entail) >= 0.5); if none does, test the
            concatenation of the top-2 and top-3 candidates (multi-turn support) and
            fall back to top1
  session   every turn of the speaker in the session (conservative)
Controlled errors applied to the gold links
  missing p each gold edge dropped with probability p; an observation left without
            edges becomes unattributed (no recorded parent, cannot be revoked)
  wrong q   each gold edge replaced, with probability q, by a random other turn of the
            same speaker and session
Outputs runs/provenance/<method>.json  {obs_key: [dia ids]}  and metrics.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

import numpy as np

from eval.common import DEV_CONVS, LOCOMO_PATH, RUNS, EmbCache, load_locomo, write_json

OUT = RUNS / "provenance"


def candidates(conv):
    by = defaultdict(list)
    for t in conv.turns:
        by[(t.session, t.speaker)].append(t)
    return by


def edge_metrics(pred: dict, gold: dict):
    tp = fp = fn = 0
    multi_total = multi_exact = multi_full = 0
    for k, g in gold.items():
        p = set(pred.get(k, []))
        g = set(g)
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
        if len(g) >= 2:
            multi_total += 1
            multi_full += g <= p
            multi_exact += g == p
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(1e-9, prec + rec),
            "obs_fully_covered": sum(set(g) <= set(pred.get(k, [])) for k, g in gold.items()) / len(gold),
            "unattributed": sum(1 for k in gold if not pred.get(k)) / len(gold),
            "multi_turn_obs": multi_total, "multi_turn_all_found": multi_full / max(1, multi_total),
            "multi_turn_exact": multi_exact / max(1, multi_total), "edges_pred": tp + fp, "edges_gold": tp + fn}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    convs = [c for c in load_locomo(LOCOMO_PATH) if c.sample_id not in DEV_CONVS]
    emb = EmbCache(RUNS / "emb_locomo.npz")
    from sentence_transformers import CrossEncoder
    nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")
    lab = {v: k for k, v in nli.config.id2label.items()}
    ent = lab["entailment"]

    def p_entail(pairs):
        if not pairs:
            return np.zeros(0)
        logits = np.asarray(nli.predict(pairs, batch_size=32, show_progress_bar=False))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, ent]

    gold, methods = {}, {m: {} for m in ("top1", "thresh", "nli", "session")}
    nli_stats = {"single": 0, "pair": 0, "triple": 0, "fallback": 0}
    for conv in convs:
        cand = candidates(conv)
        for o in conv.observations:
            key = f"{conv.sample_id}|{o.key}"
            gold[key] = list(o.evidence)
            ts = cand.get((o.session, o.speaker)) or [t for t in conv.turns if t.session == o.session]
            V = np.stack([emb.get(t.body()) for t in ts])
            sims = V @ emb.get(o.text)
            order = np.argsort(-sims)
            methods["top1"][key] = [ts[order[0]].dia_id]
            methods["thresh"][key] = [ts[i].dia_id for i in order if sims[i] >= sims[order[0]] - 0.05]
            methods["session"][key] = [t.dia_id for t in ts]
            top = [ts[i] for i in order[:5]]
            pe = p_entail([(t.text, o.text) for t in top])
            keep = [t.dia_id for t, p in zip(top, pe) if p >= 0.5]
            if keep:
                nli_stats["single"] += 1
            else:
                pair_txt = " ".join(t.text for t in top[:2])
                tri_txt = " ".join(t.text for t in top[:3])
                pp = p_entail([(pair_txt, o.text), (tri_txt, o.text)])
                if pp[0] >= 0.5:
                    keep = [t.dia_id for t in top[:2]]
                    nli_stats["pair"] += 1
                elif pp[1] >= 0.5:
                    keep = [t.dia_id for t in top[:3]]
                    nli_stats["triple"] += 1
                else:
                    keep = [top[0].dia_id]
                    nli_stats["fallback"] += 1
            methods["nli"][key] = keep
        print(conv.sample_id, flush=True)
    rng = random.Random(11)
    spk = {}
    for conv in convs:
        cand = candidates(conv)
        for o in conv.observations:
            spk[f"{conv.sample_id}|{o.key}"] = [t.dia_id for t in (cand.get((o.session, o.speaker)) or [])]
    for p in (0.05, 0.1, 0.2, 0.4):
        methods[f"missing{p}"] = {k: [e for e in g if rng.random() >= p] for k, g in gold.items()}
    for q in (0.05, 0.1, 0.2, 0.4):
        mm = {}
        for k, g in gold.items():
            new = []
            for e in g:
                if rng.random() < q:
                    others = [x for x in spk[k] if x not in g] or [e]
                    new.append(rng.choice(others))
                else:
                    new.append(e)
            mm[k] = sorted(set(new))
        methods[f"wrong{q}"] = mm
    metrics = {}
    for name, mp in methods.items():
        write_json(OUT / f"{name}.json", mp)
        metrics[name] = edge_metrics(mp, gold)
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics[name].items()})
    write_json(OUT / "gold.json", gold)
    write_json(OUT / "metrics.json", {"edges": metrics, "nli_route": nli_stats, "n_obs": len(gold),
                                      "nli_model": "cross-encoder/nli-deberta-v3-small"})


if __name__ == "__main__":
    main()
