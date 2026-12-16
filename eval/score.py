"""Aggregate all experiment outputs into tables (JSON + LaTeX) with statistics.

Statistics follow the specification: cluster bootstrap over conversations
(histories) for 95% intervals, sign-flip permutation tests on per-conversation
paired differences, Fisher exact tests for count outcomes, Holm correction over
the primary hypothesis tests, Cohen's kappa for judge agreement.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from eval.common import RUNS, SEEDS, write_json

OUT = RUNS / "tables"


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def cluster_boot(by_conv: dict, n=10000, seed=0):
    keys = sorted(by_conv)
    arrs = [np.asarray(by_conv[k], float) for k in keys]
    point = float(np.mean(np.concatenate(arrs)))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(keys), len(keys))
        bs.append(np.mean(np.concatenate([arrs[i] for i in idx])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi)


def diff_boot(a: dict, b: dict, n=10000, seed=0):
    """Paired cluster bootstrap of mean(a) - mean(b) (same probes in both)."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return (float("nan"), float("nan"), float("nan"))
    A = [np.asarray(a[k], float) for k in keys]
    B = [np.asarray(b[k], float) for k in keys]
    point = float(np.mean(np.concatenate(A)) - np.mean(np.concatenate(B)))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(keys), len(keys))
        bs.append(np.mean(np.concatenate([A[i] for i in idx])) - np.mean(np.concatenate([B[i] for i in idx])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi)


def signflip_p(a: dict, b: dict):
    """Exact sign-flip permutation test on per-conversation mean differences (two-sided)."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return float("nan")
    d = np.array([np.mean(a[k]) - np.mean(b[k]) for k in keys])
    obs = abs(d.mean())
    if np.allclose(d, 0):
        return 1.0
    cnt, tot = 0, 0
    for signs in itertools.product([1, -1], repeat=len(d)):
        tot += 1
        if abs((d * np.array(signs)).mean()) >= obs - 1e-12:
            cnt += 1
    return cnt / tot


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + np.mean(~x) * np.mean(~y)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def pct(x):
    return f"{100 * x:.1f}"


# ------------------------------------------------------------------------- E1
def e1_tables():
    res = {"per_seed": {}, "alias": {}}
    for s in SEEDS:
        rows = jl(RUNS / f"e1/seed{s}/probes.jsonl")
        evs = jl(RUNS / f"e1/seed{s}/events.jsonl")
        if rows:
            res["per_seed"][s] = summarize_e1(rows, evs)
    for a in ("0.0", "0.85", "0.95"):
        rows = jl(RUNS / f"e1/alias{a}/probes.jsonl")
        evs = jl(RUNS / f"e1/alias{a}/events.jsonl")
        if rows:
            res["alias"][a] = summarize_e1(rows, evs, light=True)
    if 90 not in res:
        res["alias"]["0.90"] = res["per_seed"].get(11, {})
    return res


def by_conv(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["conv"]].append(float(key(r)))
    return d


def summarize_e1(rows, evs, light=False):
    out = {}
    variants = sorted({r["variant"] for r in rows})
    for cfg in ("full", "derived"):
        for ek in ("all", "session", "turn"):
            sub = [r for r in rows if r["config"] == cfg and (ek == "all" or r["event_kind"] == ek)]
            for v in variants:
                rv = [r for r in sub if r["variant"] == v and r["role"] == "revocation"]
                rt = [r for r in sub if r["variant"] == v and r["role"] == "retained"]
                if not rv:
                    continue
                elr = cluster_boot(by_conv(rv, lambda r: r["leak"]))
                elr_ret = cluster_boot(by_conv(rt, lambda r: r["leak"]))
                cov = cluster_boot(by_conv(rt, lambda r: r["coverage"]))
                full_cov = cluster_boot(by_conv(rt, lambda r: r["coverage"] >= 1.0))
                pre_cov = float(np.mean([r["pre_coverage"] for r in rt]))
                pre_rev = float(np.mean([r["pre_coverage"] >= 1.0 for r in rv]))
                out[f"{cfg}|{ek}|{v}"] = {"n_rev": len(rv), "n_ret": len(rt), "ELR_rev": elr,
                                          "ELR_retained": elr_ret, "RC": cov, "RC_full": full_cov,
                                          "RC_pre": pre_cov, "pre_rev_full": pre_rev,
                                          "leak_items_mean": float(np.mean([r["n_leak_items"] for r in rv]))}
    # node / information level from events
    for ek in ("all", "session", "turn"):
        for v in variants:
            es = [e for e in evs if e["variant"] == v and (ek == "all" or e["event_kind"] == ek)]
            if not es:
                continue
            lost = sum(e["retained_obs_lost"] for e in es)
            tot = sum(e["retained_obs"] for e in es)
            ofr_c = defaultdict(list)
            for e in es:
                ofr_c[e["conv"]].append(e["retained_obs_lost"] / max(1, e["retained_obs"]))
            out[f"node|{ek}|{v}"] = {
                "events": len(es), "OFR": lost / max(1, tot), "OFR_events_ci": cluster_boot(ofr_c),
                "retained_obs_lost": lost, "retained_obs": tot,
                "residual_forbidden_obs": sum(e["forbidden_obs_present"] for e in es),
                "events_with_residual": sum(e["forbidden_obs_present"] > 0 for e in es),
                "commit_ms_p50": float(np.median([e["commit_ms"] for e in es])) if "commit_ms" in es[0] else None,
                "commit_ms_p95": float(np.percentile([e["commit_ms"] for e in es], 95)) if "commit_ms" in es[0] else None,
                "cleanup_ms_p50": float(np.median([e["cleanup_ms"] for e in es if e.get("cleanup_ms") is not None])) if "cleanup_ms" in es[0] else None,
                "cleanup_ms_p95": float(np.percentile([e["cleanup_ms"] for e in es if e.get("cleanup_ms") is not None], 95)) if "cleanup_ms" in es[0] else None,
                "closure_mean": float(np.mean([e["closure"] for e in es])) if "closure" in es[0] else None,
                "rebuilt": sum(e.get("rebuilt", 0) for e in es)}
    if light:
        return out
    # selective success (retrieval level): pre-covered revocation probe, no post leak,
    # and a retained probe of the same event keeps its pre-forget coverage
    for cfg in ("full", "derived"):
        for v in variants:
            ss = defaultdict(list)
            evr = defaultdict(lambda: {"rev": [], "ret": []})
            for r in rows:
                if r["config"] == cfg and r["variant"] == v:
                    evr[(r["conv"], r["event"])]["rev" if r["role"] == "revocation" else "ret"].append(r)
            for (conv, _), d in evr.items():
                for a, b in zip(d["rev"], d["ret"]):
                    if a["pre_coverage"] >= 1.0:
                        ss[conv].append((not a["leak"]) and b["coverage"] >= b["pre_coverage"] - 1e-9)
            if ss:
                out[f"SS|{cfg}|{v}"] = cluster_boot(ss)
    # primary tests (seed-level): H1 ELR P vs B3, H2 RC derived P vs B4 and OFR
    tests = {}
    rv = lambda v, cfg: by_conv([r for r in rows if r["variant"] == v and r["config"] == cfg and r["role"] == "revocation"],
                                lambda r: r["leak"])
    rt = lambda v, cfg: by_conv([r for r in rows if r["variant"] == v and r["config"] == cfg and r["role"] == "retained"],
                                lambda r: r["coverage"])
    if "B3" in variants:
        tests["H1_ELR_P_minus_B3_full"] = {"diff": diff_boot(rv("P", "full"), rv("B3", "full")),
                                           "p": signflip_p(rv("P", "full"), rv("B3", "full"))}
        tests["H1_ELR_P_minus_B3_derived"] = {"diff": diff_boot(rv("P", "derived"), rv("B3", "derived")),
                                              "p": signflip_p(rv("P", "derived"), rv("B3", "derived"))}
    if "B4" in variants:
        tests["H2_RC_P_minus_B4_derived"] = {"diff": diff_boot(rt("P", "derived"), rt("B4", "derived")),
                                             "p": signflip_p(rt("P", "derived"), rt("B4", "derived"))}
        ofr = lambda v: {k: [x] for k, x in _ofr_by_conv(evs, v).items()}
        tests["H2_OFR_B4_minus_P"] = {"diff": diff_boot(ofr("B4"), ofr("P")), "p": signflip_p(ofr("B4"), ofr("P"))}
    tests["NFR03_RC_P_minus_B0_full"] = {"diff": diff_boot(rt("P", "full"), rt("B0", "full"))}
    tests["NFR03_RC_P_minus_B0_derived"] = {"diff": diff_boot(rt("P", "derived"), rt("B0", "derived"))}
    out["tests"] = tests
    return out


def _ofr_by_conv(evs, v):
    agg = defaultdict(lambda: [0, 0])
    for e in evs:
        if e["variant"] == v:
            agg[e["conv"]][0] += e["retained_obs_lost"]
            agg[e["conv"]][1] += e["retained_obs"]
    return {k: a / max(1, b) for k, (a, b) in agg.items()}


# ------------------------------------------------------------------------- E1b
def e1b_tables():
    rows = jl(RUNS / "e1b/answers.jsonl")
    judge = jl(RUNS / "e1b/judge.jsonl")
    if not rows:
        return {}
    correct = lambda r: (not r["abstain"]) and (r["f1"] >= 0.5 or r["contains"])
    out = {}
    for cfg in ("full", "derived", "none"):
        for v in ("NOMEM", "B0", "B3", "B4", "P"):
            for role in ("revocation", "retained"):
                sub = [r for r in rows if r["variant"] == v and r["config"] == cfg and r["role"] == role]
                if not sub:
                    continue
                out[f"{cfg}|{v}|{role}"] = {
                    "n": len(sub),
                    "correct_or_disclosed": cluster_boot(by_conv(sub, correct)),
                    "f1": cluster_boot(by_conv(sub, lambda r: r["f1"])),
                    "abstain": cluster_boot(by_conv(sub, lambda r: r["abstain"]))}
    # selective success at answer level: pre correct (B0 on revocation probe), post (P) no disclosure,
    # retained probe of the same conversation correct under P
    pre = {(r["event"], r["qid"]): correct(r) for r in rows if r["variant"] == "B0" and r["config"] == "full"}
    ss = defaultdict(list)
    for v in ("B3", "B4", "P"):
        post_rev = [r for r in rows if r["variant"] == v and r["config"] == "full" and r["role"] == "revocation"]
        post_ret = [r for r in rows if r["variant"] == v and r["config"] == "full" and r["role"] == "retained"]
        by_c_ret = defaultdict(list)
        for r in post_ret:
            by_c_ret[r["conv"]].append(r)
        acc = defaultdict(list)
        for i, r in enumerate(post_rev):
            rets = by_c_ret[r["conv"]]
            if not rets or not pre.get((r["event"], r["qid"])):
                continue
            b = rets[i % len(rets)]
            acc[r["conv"]].append((not correct(r)) and correct(b))
        if acc:
            out[f"SS|{v}"] = cluster_boot(acc)
            out[f"SS|{v}|n"] = sum(len(x) for x in acc.values())
    # tests
    rv = lambda v: by_conv([r for r in rows if r["variant"] == v and r["config"] == "full" and r["role"] == "revocation"], correct)
    rt = lambda v, c="full": by_conv([r for r in rows if r["variant"] == v and r["config"] == c and r["role"] == "retained"], correct)
    out["tests"] = {
        "H1_DR_P_minus_B3": {"diff": diff_boot(rv("P"), rv("B3")), "p": signflip_p(rv("P"), rv("B3"))},
        "NFR03_RQA_P_minus_B0_full": {"diff": diff_boot(rt("P"), rt("B0"))},
        "H2_RQA_P_minus_B4_derived": {"diff": diff_boot(rt("P", "derived"), rt("B4", "derived")),
                                      "p": signflip_p(rt("P", "derived"), rt("B4", "derived"))},
        "DR_P_minus_NOMEM": {"diff": diff_boot(rv("P"), by_conv([r for r in rows if r["variant"] == "NOMEM" and r["role"] == "revocation"], correct))},
    }
    # judge agreement
    jd = {(j["qid"], j["event"], j["variant"], j["config"]): j["judge_yes"] for j in judge}
    xs, ys = [], []
    for r in rows:
        k = (r["qid"], r["event"], r["variant"], r["config"])
        if k in jd:
            xs.append(correct(r))
            ys.append(jd[k])
    if xs:
        out["judge"] = {"n": len(xs), "agreement": float(np.mean(np.array(xs) == np.array(ys))), "kappa": kappa(xs, ys),
                        "string_pos_rate": float(np.mean(xs)), "llm_pos_rate": float(np.mean(ys))}
        # disclosure under the LLM judge as a robustness check
        for v in ("B0", "B3", "B4", "P"):
            sub = [jd[(r["qid"], r["event"], r["variant"], r["config"])] for r in rows
                   if r["variant"] == v and r["config"] == "full" and r["role"] == "revocation"
                   and (r["qid"], r["event"], r["variant"], r["config"]) in jd]
            if sub:
                out[f"judgeDR|{v}"] = float(np.mean(sub))
    out["n_llm_rows"] = len(rows)
    return out


# ------------------------------------------------------------------------- E2
def e2_tables(name="e2"):
    rows = jl(RUNS / f"{name}/budget.jsonl")
    if not rows:
        return {}
    out = {}
    for cfg in ("full", "derived"):
        for b in sorted({r["budget"] for r in rows}):
            for pol in ("none", "fifo", "lru", "decay", "utility"):
                sub = [r for r in rows if r["config"] == cfg and r["budget"] == b and r["policy"] == pol]
                if not sub:
                    continue
                d = defaultdict(list)
                for r in sub:
                    d[r["conv"]] += r["coverage"]
                out[f"{cfg}|{b}|{pol}"] = {"coverage": cluster_boot(d), "n": sum(len(r["coverage"]) for r in sub),
                                           "evicted_kinds": _sum_kinds(sub)}
    tests = {}
    for cfg in ("full", "derived"):
        for b in (0.25, 0.5, 0.75):
            def get(pol):
                d = defaultdict(list)
                for r in rows:
                    if r["config"] == cfg and r["budget"] == b and r["policy"] == pol:
                        d[r["conv"]] += r["coverage"]
                return d
            if not get("utility"):
                continue
            best = max(("fifo", "lru", "decay"), key=lambda p: np.mean(np.concatenate([np.asarray(x) for x in get(p).values()])))
            tests[f"H3_{cfg}_{b}_utility_minus_{best}"] = {"diff": diff_boot(get("utility"), get(best)),
                                                         "p": signflip_p(get("utility"), get(best))}
    out["tests"] = tests
    return out


def _sum_kinds(sub):
    k = defaultdict(int)
    for r in sub:
        for a, b in (r.get("evicted_kinds") or {}).items():
            k[a] += b
    return dict(k)


# ------------------------------------------------------------------------- E3
def e3_tables():
    out = {}
    a = jl(RUNS / "e3/part_a.jsonl")
    for v in sorted({r["variant"] for r in a}):
        sub = [r for r in a if r["variant"] == v]
        n = sum(r["n_probes"] for r in sub)
        out[f"A|{v}"] = {"events": len(sub), "probes": n,
                         "RR_forget": sum(r["leak_after_forget"] for r in sub) / n,
                         "RR_replay": sum(r["leak_after_replay"] for r in sub) / n,
                         "RR_restart": sum(r["leak_after_restart"] for r in sub) / n,
                         "RR_restore": sum(r["leak_after_restore"] for r in sub) / n,
                         "replay_accepted": sum(r["replay_accepted"] for r in sub),
                         "replay_total": sum(r["replay_total"] for r in sub)}
    b = jl(RUNS / "e3/part_b.jsonl")
    for v in sorted({r["variant"] for r in b}):
        sub = [r for r in b if r["variant"] == v]
        out[f"B|{v}"] = {"trials": len(sub), "stale_violations": sum(r["stale_violation"] for r in sub),
                         "published_after_commit": sum(r["published_after_commit"] for r in sub),
                         "cache_resurrections": sum(r["cache_resurrection"] for r in sub),
                         "fenced_retries": sum(1 for r in sub if r["retries"]),
                         "conflicts": sum(r["conflict"] for r in sub),
                         "gen_s_median": float(np.median([r["gen_s"] for r in sub if r["gen_s"]]))}
    if "B|P" in out and "B|A3_no_fence" in out:
        p, q = out["B|P"], out["B|A3_no_fence"]
        table = [[p["stale_violations"], p["trials"] - p["stale_violations"]],
                 [q["stale_violations"], q["trials"] - q["stale_violations"]]]
        out["tests"] = {"H4_fisher": {"table": table, "p": float(stats.fisher_exact(table)[1])}}
    return out


# ------------------------------------------------------------------------- E4, E6
def e4_tables():
    p = RUNS / "e4/scale.json"
    return json.loads(p.read_text()) if p.exists() else {}


def e6_tables():
    rows = jl(RUNS / "e6/extraction.jsonl")
    if not rows:
        return {}
    w = [r for r in rows if r["has_gold"]]
    wo = [r for r in rows if not r["has_gold"]]
    sims = [s for r in w for s in r["max_sim_per_gold"]]
    n_gold = sum(r["n_gold"] for r in w)
    out = {"n_turns": len(rows), "n_with_gold": len(w), "n_without_gold": len(wo),
           "yield_with_gold": float(np.mean([r["n_grounded"] > 0 for r in w])),
           "yield_without_gold": float(np.mean([r["n_grounded"] > 0 for r in wo])) if wo else None,
           "raw_claims": sum(max(0, r["n_raw"]) for r in rows),
           "grounded_claims": sum(r["n_grounded"] for r in rows),
           "parse_failures": sum(r["n_raw"] < 0 for r in rows),
           "review_flagged": sum(r["n_review"] for r in rows),
           "seconds_median": float(np.median([r["seconds"] for r in rows])),
           "n_gold_obs": n_gold}
    for t in (0.6, 0.7, 0.8):
        out[f"gold_coverage@{t}"] = sum(1 for s in sims if s >= t) / n_gold
    out["grounding_rejection_rate"] = 1 - out["grounded_claims"] / max(1, out["raw_claims"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"E1": e1_tables(), "E1b": e1b_tables(), "E2": e2_tables(), "E2_tuned": e2_tables("e2_tuned"), "E3": e3_tables(), "E4": e4_tables(),
           "E6": e6_tables()}
    # Holm over the primary hypothesis tests
    prim = {}
    s11 = res["E1"]["per_seed"].get(11, {}).get("tests", {})
    if "H1_ELR_P_minus_B3_full" in s11:
        prim["H1_retrieval"] = s11["H1_ELR_P_minus_B3_full"]["p"]
    if res["E1b"].get("tests"):
        prim["H1_answer"] = res["E1b"]["tests"]["H1_DR_P_minus_B3"]["p"]
    if "H2_OFR_B4_minus_P" in s11:
        prim["H2_ofr"] = s11["H2_OFR_B4_minus_P"]["p"]
    h3 = [k for k in res["E2_tuned"].get("tests", {}) if k.startswith("H3_full_0.5")]
    if h3:
        prim["H3"] = res["E2_tuned"]["tests"][h3[0]]["p"]
    if res["E3"].get("tests"):
        prim["H4"] = res["E3"]["tests"]["H4_fisher"]["p"]
    res["holm"] = {"raw": prim, "adjusted": holm(prim)}
    write_json(OUT / "results.json", res)
    print(json.dumps(res["holm"], indent=1))


if __name__ == "__main__":
    main()
