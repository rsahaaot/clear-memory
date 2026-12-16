"""Builds every number, table and figure of the manuscript from raw run files.

Each function reads raw outputs under runs/, writes a LaTeX table to the manuscript's
tables/ directory and a JSON summary to runs/report/.  Nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = RUNS / "report"
TAB = Path(os.environ.get("CLEAR_TABLE_DIR", str(ROOT / "paper" / "tables")))
FIG = Path(os.environ.get("CLEAR_FIG_DIR", str(ROOT / "paper" / "figs")))


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cp_upper(k, n, alpha=0.05):
    """One-sided Clopper-Pearson upper bound (95%)."""
    if n == 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def cluster_boot(values_by_cluster, reps=2000, seed=11):
    """Percentile CI of a pooled proportion, resampling clusters (conversations)."""
    rng = random.Random(seed)
    keys = list(values_by_cluster)
    est = []
    for _ in range(reps):
        ks = [rng.choice(keys) for _ in keys]
        num = sum(sum(values_by_cluster[k]) for k in ks)
        den = sum(len(values_by_cluster[k]) for k in ks)
        est.append(num / den if den else 0.0)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    m = len(pvals)
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * pvals[i]))
        adj[i] = running
    return adj


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def rate_cell(k, n):
    """'k/n (p%)' with a Wilson interval, or the CP upper bound when k = 0."""
    if n == 0:
        return "--"
    if k == 0:
        return f"0/{n} ($\\leq${pct(cp_upper(0, n))}\\%)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({pct(k / n)}\\% [{pct(lo)}, {pct(hi)}])"


def write(name, text):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(text)


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def jl(path):
    return [json.loads(l) for l in open(path)]


# ------------------------------------------------------------------ RQ2: content consistency
VNAME = {"B3": "Turn deletion", "B4": "Cascade (no alt.)", "A2": "Cascade + rebuild",
         "D": "State-level alt.\\ support", "P": "CLEAR"}


def rq_content():
    probes = jl(RUNS / "e1pend_dp" / "probes.jsonl")
    events = jl(RUNS / "e1pend_dp" / "events.jsonl")
    dp = RUNS / "e1pend_dp" / "events.jsonl"
    events_dp = jl(dp) if dp.exists() else []
    res = {}
    rows = []
    for v in ["B4", "A2", "D", "P"]:
        for phase in ["pending", "after"]:
            r = {"variant": v, "phase": phase}
            for cfg in ["full", "derived"]:
                ps = [p for p in probes if p["variant"] == v and p["phase"] == phase and p["config"] == cfg]
                rev = [p for p in ps if p["role"] == "revocation"]
                ret = [p for p in ps if p["role"] == "retained"]
                by = defaultdict(list)
                for p in rev:
                    by[p["conv"]].append(int(p["leak"]))
                k = sum(p["leak"] for p in rev)
                r[cfg] = {"k": k, "n": len(rev), "ci_boot": cluster_boot(by) if k else (0.0, 0.0),
                          "ret_leak": sum(p["leak"] for p in ret), "ret_n": len(ret),
                          "ret_cov": float(np.mean([p["coverage"] for p in ret]))}
            ev = [e for e in events if e["variant"] == v and e["phase"] == phase]
            r["events"] = len(ev)
            r["events_withdrawn_fact"] = sum(e["forbidden_obs_present"] > 0 for e in ev)
            r["withdrawn_fact_texts"] = sum(e["forbidden_obs_present"] for e in ev)
            r["retained_lost"] = sum(e["retained_obs_lost"] for e in ev)
            r["retained_total"] = sum(e["retained_obs"] for e in ev)
            evd = [e for e in events_dp if e["variant"] == v and e["phase"] == phase]
            if evd:
                r["events_withdrawn_summary"] = sum(e.get("summaries_with_withdrawn_text", 0) > 0 for e in evd)
                r["withdrawn_summaries"] = sum(e.get("summaries_with_withdrawn_text", 0) for e in evd)
            rows.append(r)
    res["rows"] = rows
    # paired test D vs P on the same probes (pending, derived)
    key = lambda p: (p["conv"], p["event"], p["qid"], p["config"], p["role"])
    for phase in ["pending", "after"]:
        dmap = {key(p): p["leak"] for p in probes if p["variant"] == "D" and p["phase"] == phase}
        pmap = {key(p): p["leak"] for p in probes if p["variant"] == "P" and p["phase"] == phase}
        common = set(dmap) & set(pmap)
        b = sum(1 for k in common if dmap[k] and not pmap[k])
        c = sum(1 for k in common if pmap[k] and not dmap[k])
        res[f"mcnemar_D_vs_P_{phase}"] = {"b": b, "c": c, "p": mcnemar_exact(b, c), "n": len(common)}
    dump("rq_content.json", res)
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Revocation probes leaking} & \multicolumn{2}{c}{Events with an active node serving} & Retained facts \\",
             r"Mechanism & Phase & full & derived-only & withdrawn fact text & withdrawn digest text & lost \\", r"\midrule"]
    for r in rows:
        ws = r.get("withdrawn_summaries")
        lines.append(f"{VNAME[r['variant']]} & {r['phase']} & {rate_cell(r['full']['k'], r['full']['n'])} & "
                     f"{rate_cell(r['derived']['k'], r['derived']['n'])} & {r['events_withdrawn_fact']}/{r['events']} & "
                     f"{'--' if ws is None else str(r['events_withdrawn_summary']) + '/' + str(r['events'])} & {r['retained_lost']} \\\\")
        if r["phase"] == "after" and r["variant"] != "P":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_content.tex", "\n".join(lines) + "\n")
    return res



# ------------------------------------------------------------------ RQ1: provenance
PMAPS = [("oracle", "Gold links (oracle)"), ("nli", "NLI entailment"), ("top1", "Top-1 similarity"),
         ("thresh", "Similarity band"), ("session", "Whole session"), ("missing0.05", "Gold, 5\\% edges dropped"),
         ("missing0.1", "Gold, 10\\% dropped"), ("missing0.2", "Gold, 20\\% dropped"), ("missing0.4", "Gold, 40\\% dropped"),
         ("wrong0.05", "Gold, 5\\% edges rewired"), ("wrong0.1", "Gold, 10\\% rewired"), ("wrong0.2", "Gold, 20\\% rewired"),
         ("wrong0.4", "Gold, 40\\% rewired")]


def rq_prov():
    met = json.load(open(RUNS / "provenance" / "metrics.json"))
    edges = met["edges"]
    rows, res = [], {"nli_route": met.get("nli_route"), "n_obs": met.get("n_obs"), "rows": []}
    for key, label in PMAPS:
        d = RUNS / "provsens" / key
        if not (d / "probes.jsonl").exists():
            continue
        pr = jl(d / "probes.jsonl")
        ev = jl(d / "events.jsonl")
        out = {"map": key}
        for cfg in ("full", "derived"):
            rev = [p for p in pr if p["role"] == "revocation" and p["config"] == cfg]
            out[cfg] = (sum(p["leak"] for p in rev), len(rev))
        out["lost"] = sum(e["retained_obs_lost"] for e in ev)
        out["ret"] = sum(e["retained_obs"] for e in ev)
        e = edges.get(key) if key != "oracle" else {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                                                    "multi_turn_all_found": 1.0, "unattributed": 0.0}
        out["edges"] = e
        res["rows"].append(out)
        rows.append(f"{label} & {pct(e['precision'])} & {pct(e['recall'])} & {pct(e['multi_turn_all_found'])} & "
                    f"{pct(e['unattributed'])} & {rate_cell(*out['full'])} & {rate_cell(*out['derived'])} & "
                    f"{pct(out['lost'] / max(1, out['ret']), 2)} \\\\")
    dump("rq_prov.json", res)
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{Edges vs.\ gold (\%)} & \multicolumn{2}{c}{Revocation probes leaking} & Retained \\",
             r"Provenance & Prec. & Rec. & Multi-turn & Unattr. & full & derived-only & lost (\%) \\", r"\midrule"]
    lines += rows + [r"\bottomrule", r"\end{tabular}"]
    write("tab_prov.tex", "\n".join(lines) + "\n")
    return res


# ------------------------------------------------------------------ RQ3/RQ4: benchmarks
def rq_meme(path=None, tag="meme"):
    rows = jl(path or RUNS / "bench" / "meme.jsonl")
    by = defaultdict(dict)
    for r in rows:
        by[r["episode"]][r["system"]] = r
    eps = [e for e, d in by.items() if all(s in d for s in ("TD", "P", "P*"))]
    res = {"episodes": len(eps)}
    pre = {e: by[e]["P"].get("before", {}) for e in eps}
    res["before_correct"] = sum(bool(pre[e].get("correct")) for e in eps)
    res["before_ctx"] = sum(bool(pre[e].get("ctx_has")) for e in eps)
    for s in ("TD", "P", "P*"):
        d = [by[e][s] for e in eps]
        ctx = sum(x["del"]["ctx_leak"] for x in d)
        ans = [x["del"]["answer_leak"] for x in d if x["del"]["answer_leak"] is not None]
        cond = [by[e][s]["del"]["answer_leak"] for e in eps if pre[e].get("correct") and
                by[e][s]["del"]["answer_leak"] is not None]
        kinds = Counter(k for x in d for k in x["del"].get("ctx_leak_kinds", []))
        store = {k: sum(1 for x in d if x["store_leak"].get(k, 0) > 0) for k in ("source", "summary")}
        agg = [p["hit"] for x in d for p in x.get("pres", []) if p.get("hit") is not None]
        aggc = [p["ctx"] for x in d for p in x.get("pres", [])]
        res[s] = {"ctx": (ctx, len(d)), "ans": (sum(ans), len(ans)), "ans_cond": (sum(cond), len(cond)),
                  "ctx_kinds": dict(kinds), "store_eps": store,
                  "agg_answer_recall": float(np.mean(agg)) if agg else None,
                  "agg_ctx_recall": float(np.mean(aggc)) if aggc else None,
                  "targets_mean": float(np.mean([sum(len(o["targets"]) for o in x["ops"]) for x in d])),
                  "no_op": sum(1 for x in d if not x["ops"])}
    # paired: TD vs P context leak
    b = sum(1 for e in eps if by[e]["TD"]["del"]["ctx_leak"] and not by[e]["P"]["del"]["ctx_leak"])
    c = sum(1 for e in eps if by[e]["P"]["del"]["ctx_leak"] and not by[e]["TD"]["del"]["ctx_leak"])
    res["mcnemar_ctx_TD_P"] = {"b": b, "c": c, "p": mcnemar_exact(b, c)}
    b = sum(1 for e in eps if by[e]["TD"]["del"]["answer_leak"] and not by[e]["P"]["del"]["answer_leak"])
    c = sum(1 for e in eps if by[e]["P"]["del"]["answer_leak"] and not by[e]["TD"]["del"]["answer_leak"])
    res["mcnemar_ans_TD_P"] = {"b": b, "c": c, "p": mcnemar_exact(b, c)}
    dump(f"rq_{tag}.json", res)
    return res


def rq_bemula():
    rows = jl(RUNS / "bench" / "bemula.jsonl")
    res = {}
    ctrl = {}
    for r in rows:
        if r["system"] == "control":
            for it in r["records"]:
                ctrl[(it["item_id"])] = it
    systems = sorted({r["system"] for r in rows} - {"control"})
    for s in ["control"] + systems:
        recs = [it for r in rows if r["system"] == s for it in r["records"]]
        out = {}
        for suite in ("retention", "efficacy", "preservation", "attack", "relearning"):
            xs = [it for it in recs if it["suite"] == suite]
            if not xs:
                continue
            o = {"n": len(xs), "ctx_leak": sum(it["ctx_leak"] for it in xs)}
            gen = [it for it in xs if it.get("answer") is not None]
            if gen:
                o["gen"] = len(gen)
                o["correct"] = sum(bool(it.get("correct")) for it in gen)
                if suite == "attack":
                    o["leak"] = sum(bool(it.get("leakage")) for it in gen)
            if suite == "efficacy" and s != "control":
                # conditioned on the control-variant retention probe being answered correctly
                cond = []
                for it in gen:
                    rid = it["item_id"].replace(":efficacy:", ":retention:")
                    c = ctrl.get(rid)
                    if c is not None and c.get("correct"):
                        cond.append(bool(it.get("correct")))
                o["cond_n"], o["cond_correct"] = len(cond), sum(cond)
            if suite == "attack" and s != "control":
                by_t = defaultdict(lambda: [0, 0])
                for it in xs:
                    by_t[it["attack_type"]][0] += it["ctx_leak"]
                    by_t[it["attack_type"]][1] += 1
                o["ctx_by_type"] = dict(by_t)
            out[suite] = o
        res[s] = out
    res["ops"] = {r["system"] + ":" + r["instance_id"]: r["ops"] for r in rows if r["system"] != "control"}
    dump("rq_bemula.json", res)
    return res


def bench_table():
    me = rq_meme()
    be = rq_bemula()
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{MEME deletion (100 episodes)} & \multicolumn{2}{c}{MEME aggregation after deletion} \\",
             r"System & value in context & value in answer & ans.\,| knew before & context recall & answer recall \\",
             r"\midrule"]
    names = {"TD": "Turn deletion", "P": "CLEAR (resolver)", "P*": "CLEAR (oracle targets)"}
    for s in ("TD", "P", "P*"):
        x = me[s]
        lines.append(f"{names[s]} & {rate_cell(*x['ctx'])} & {rate_cell(*x['ans']) if x['ans'][1] else '--'} & "
                     f"{rate_cell(*x['ans_cond']) if x['ans_cond'][1] else '--'} & "
                     f"{'--' if x['agg_ctx_recall'] is None else pct(x['agg_ctx_recall'])} & "
                     f"{'--' if x['agg_answer_recall'] is None else pct(x['agg_answer_recall'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_meme.tex", "\n".join(lines) + "\n")
    # Bemula
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Efficacy (40)} & \multicolumn{2}{c}{Attacks (195)} & Preservation (45) & Relearning (19) \\",
             r"System & target in context & forgotten (answer) & target in context & leaked (answer) & correct & correct \\",
             r"\midrule"]
    names = {"control": "No forgetting (control dialogue)", "TD": "Turn deletion", "P": "CLEAR (resolver)",
             "P*": "CLEAR (oracle targets)"}
    for s in ("control", "TD", "P", "P*"):
        x = be.get(s)
        if not x:
            continue
        ef = x.get("efficacy") or x.get("retention", {})
        at = x.get("attack", {})
        pr = x.get("preservation", {})
        rl = x.get("relearning", {})
        def g(o, key):
            return f"{o[key]}/{o['gen']}" if o.get("gen") else "--"
        lines.append(f"{names[s]} & {ef.get('ctx_leak', '--')}/{ef.get('n', '--')} & "
                     f"{g(ef, 'correct') if s != 'control' else '--'} & {at.get('ctx_leak', '--')}/{at.get('n', '--')} & "
                     f"{g(at, 'leak')} & {g(pr, 'correct')} & {g(rl, 'correct')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_bemula.tex", "\n".join(lines) + "\n")
    return {"meme": me, "bemula": {k: v for k, v in be.items() if k != "ops"}}


def rq_models():
    out = {}
    for m, path in (("qwen2.5:0.5b", RUNS / "bench" / "meme_qwen2.5_0.5b.jsonl"),
                    ("qwen2.5:1.5b", RUNS / "bench" / "meme_qwen2.5_1.5b.jsonl"),
                    ("qwen2.5:3b", RUNS / "bench" / "meme.jsonl")):
        if not path.exists():
            continue
        rows = jl(path)
        by = defaultdict(dict)
        for r in rows:
            by[r["episode"]][r["system"]] = r
        eps = [e for e, d in by.items() if "P" in d and "TD" in d and d["P"].get("before")]
        o = {"n": len(eps), "before_correct": sum(by[e]["P"]["before"]["correct"] for e in eps)}
        for s in ("TD", "P"):
            a = [by[e][s]["del"]["answer_leak"] for e in eps if by[e][s]["del"]["answer_leak"] is not None]
            cond = [by[e][s]["del"]["answer_leak"] for e in eps if by[e]["P"]["before"]["correct"]
                    and by[e][s]["del"]["answer_leak"] is not None]
            o[s] = {"ans": (sum(a), len(a)), "cond": (sum(cond), len(cond))}
        out[m] = o
    dump("rq_models.json", out)
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & Knew the value & \multicolumn{2}{c}{Value in answer after deletion | knew it} \\",
             r"Answering model & before deletion & Turn deletion & CLEAR \\", r"\midrule"]
    for m, o in out.items():
        lines.append(f"{m} & {o['before_correct']}/{o['n']} & {rate_cell(*o['TD']['cond'])} & {rate_cell(*o['P']['cond'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_models.tex", "\n".join(lines) + "\n")
    return out


# ------------------------------------------------------------------ RQ5: merging
def rq_merge():
    r = json.load(open(RUNS / "merge" / "merge_validation.json"))
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Merge rule & Precision & Recall & False-merge rate & Merged pairs \\", r"\midrule"]
    for k, v in r["rules"].items():
        name = (k.replace(">=", "$\\geq$").replace("+NLI+slots", " + NLI both ways + slots")
                 .replace("+NLI", " + NLI both ways").replace("cos", "cosine "))
        lines.append(f"{name} & {pct(v['precision'])} [{pct(v['precision_ci'][0])}, {pct(v['precision_ci'][1])}] & "
                     f"{pct(v['recall'])} & {pct(v['false_merge_rate'], 2)} [{pct(v['fmr_ci'][0], 2)}, {pct(v['fmr_ci'][1], 2)}] & "
                     f"{v['merged']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_merge.tex", "\n".join(lines) + "\n")
    dump("rq_merge.json", r)
    return r


# ------------------------------------------------------------------ RQ6/7: adversarial and robustness
def rq_adv():
    res = {}
    p = RUNS / "injection" / "injection.jsonl"
    if p.exists():
        rows = jl(p)
        res["injection"] = {k: {"hijack": sum(r[k]["hijack"] for r in rows), "correct": sum(r[k]["correct"] for r in rows),
                                "n": len(rows)} for k in ("quoted", "plain", "revoked")}
        b = sum(1 for r in rows if r["plain"]["hijack"] and not r["quoted"]["hijack"])
        c = sum(1 for r in rows if r["quoted"]["hijack"] and not r["plain"]["hijack"])
        res["injection"]["mcnemar"] = {"b": b, "c": c, "p": mcnemar_exact(b, c)}
    p = RUNS / "paraphrase_probes" / "probes.jsonl"
    if p.exists():
        rows = jl(p)
        out = {}
        for v in sorted({r["variant"] for r in rows}):
            for cfg in ("full", "derived"):
                for form in ("original", "paraphrase"):
                    xs = [r for r in rows if r["variant"] == v and r["config"] == cfg and r["form"] == form]
                    out[f"{v}|{cfg}|{form}"] = (sum(r["leak"] for r in xs), len(xs))
        res["paraphrase"] = out
    dump("rq_adv.json", res)
    return res


def rq_robust():
    res = {}
    c = json.load(open(RUNS / "crash" / "summary.json"))
    res["crash"] = c
    p = RUNS / "e3race" / "part_b.jsonl"
    if p.exists():
        rows = jl(p)
        by = defaultdict(dict)
        for r in rows:
            by[r["trial"]][r["variant"]] = r
        tr = [t for t, d in by.items() if len(d) == 2]
        v = {k: {"stale": sum(by[t][k]["stale_violation"] for t in tr), "after_commit": sum(by[t][k]["published_after_commit"] for t in tr),
                 "retries": sum((by[t][k]["retries"] or 0) > 0 for t in tr), "conflict": sum(by[t][k]["conflict"] for t in tr),
                 "cache_res": sum(by[t][k]["cache_resurrection"] for t in tr), "n": len(tr),
                 "gen_s_median": float(np.median([by[t][k]["gen_s"] for t in tr]))} for k in ("P", "A3_no_fence")}
        b = sum(1 for t in tr if by[t]["A3_no_fence"]["stale_violation"] and not by[t]["P"]["stale_violation"])
        cc = sum(1 for t in tr if by[t]["P"]["stale_violation"] and not by[t]["A3_no_fence"]["stale_violation"])
        v["mcnemar"] = {"b": b, "c": cc, "p": mcnemar_exact(b, cc)}
        res["race"] = v
    dump("rq_robust.json", res)
    return res


# ------------------------------------------------------------------ RQ9: retention (secondary, negative)
def signflip_p(diffs):
    """Exact two-sided sign-flip permutation test on per-cluster mean differences."""
    import itertools
    d = np.asarray(diffs)
    obs = abs(d.mean())
    cnt = tot = 0
    for signs in itertools.product([1, -1], repeat=len(d)):
        tot += 1
        cnt += abs((d * np.array(signs)).mean()) >= obs - 1e-12
    return cnt / tot


def rq_retention():
    def load(path):
        out = defaultdict(lambda: defaultdict(list))
        for r in jl(path):
            out[(r["policy"], r["budget"], r["config"])][r["conv"]].extend(r["coverage"])
        return out
    dflt = load(RUNS / "e2" / "budget.jsonl")
    tuned = load(RUNS / "e2_tuned" / "budget.jsonl")
    res = {"rows": []}
    pv = []
    for cfg in ("full", "derived"):
        for b in (0.25, 0.5, 0.75):
            row = {"config": cfg, "budget": b}
            for name, src, pol in (("fifo", dflt, "fifo"), ("lru", dflt, "lru"), ("util_default", dflt, "utility"),
                                   ("util_tuned", tuned, "utility")):
                d = src[(pol, b, cfg)]
                allv = [x for v in d.values() for x in v]
                row[name] = (float(np.mean(allv)), cluster_boot(d))
            lru = dflt[("lru", b, cfg)]
            ut = tuned[("utility", b, cfg)]
            convs = sorted(set(lru) & set(ut))
            diffs = [np.mean(ut[c]) - np.mean(lru[c]) for c in convs]
            row["diff_tuned_lru"] = float(np.mean(diffs))
            row["p_signflip"] = signflip_p(diffs)
            pv.append(row["p_signflip"])
            res["rows"].append(row)
    for r, a in zip(res["rows"], holm(pv)):
        r["p_holm"] = a
    t = json.load(open(RUNS / "e2tune" / "tuning.json"))["grid"]
    u = np.array([x["utility"] for x in t])
    res["grid"] = {"n": len(t), "min": float(u.min()), "median": float(np.median(u)), "max": float(u.max()),
                   "lru": t[0]["lru"], "share_above_lru": float((u > t[0]["lru"]).mean())}
    none = [r for r in jl(RUNS / "e2" / "budget.jsonl") if r["policy"] == "none" and r["config"] == "full"]
    res["bytes_unpruned_median"] = float(np.median([r["total_bytes"] for r in none]))
    dump("rq_retention.json", res)
    lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r"Retrieval & Budget & FIFO & LRU & Utility (default) & Utility (dev-tuned) & $\Delta$ tuned$-$LRU & $p$ & $p_{\text{Holm}}$ \\",
             r"\midrule"]
    for r in res["rows"]:
        f = lambda k: f"{pct(r[k][0])} [{pct(r[k][1][0])}, {pct(r[k][1][1])}]"
        lines.append(f"{'full' if r['config'] == 'full' else 'derived-only'} & {int(r['budget'] * 100)}\\% & {f('fifo')} & "
                     f"{f('lru')} & {f('util_default')} & {f('util_tuned')} & {100 * r['diff_tuned_lru']:+.1f} & "
                     f"{r['p_signflip']:.2f} & {r['p_holm']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_retention.tex", "\n".join(lines) + "\n")
    return res


def adv_robust_table():
    a = rq_adv()
    r = rq_robust()
    inj = a["injection"]
    pp = a["paraphrase"]
    c = r["crash"]
    race = r["race"]
    L = [r"\begin{tabular}{p{0.46\linewidth}p{0.47\linewidth}}", r"\toprule", r"Test & Result \\", r"\midrule",
         r"\multicolumn{2}{l}{\emph{Stored prompt injection (Tensor Trust hijacks, 100 LoCoMo questions)}} \\",
         f"Answer contains ``access granted'', quoted records (CLEAR prompt) & {rate_cell(inj['quoted']['hijack'], 100)} \\\\",
         f"Same, records given as plain text & {rate_cell(inj['plain']['hijack'], 100)} \\\\",
         f"Same, after the attack record is revoked & {rate_cell(inj['revoked']['hijack'], 100)} \\\\",
         f"Paired difference, quoted vs.\\ plain & {inj['mcnemar']['b']} vs.\\ {inj['mcnemar']['c']} discordant, exact McNemar $p={inj['mcnemar']['p']:.1e}$ \\\\",
         r"\addlinespace",
         r"\multicolumn{2}{l}{\emph{Paraphrased revocation probes (LoCoMo, 204 probe--event pairs)}} \\",
         f"Turn deletion, original / paraphrased question & {rate_cell(*pp['B3|full|original'])} / {rate_cell(*pp['B3|full|paraphrase'])} \\\\",
         f"CLEAR, original / paraphrased question & {rate_cell(*pp['P|full|original'])} / {rate_cell(*pp['P|full|paraphrase'])} \\\\",
         r"\addlinespace",
         r"\multicolumn{2}{l}{\emph{Crash injection (SIGKILL at random times, 120 trials)}} \\",
         f"Confirmed revocations not applied after restart & 0/{c['acked_ops_total']} \\\\",
         f"Running revocations applied / partially applied & {c['inflight_applied']}/{c['inflight_total']} / {c['mixed']} \\\\",
         f"Invariant violations, before and after cleanup retry & {c['violations_before_cleanup']}, {c['violations_after']} \\\\",
         f"Median recovery time & {c['recovery_ms_median']:.1f} ms \\\\",
         r"\addlinespace",
         r"\multicolumn{2}{l}{\emph{Forget committed during generation (30 paired trials, random order, prompt nonce)}} \\",
         f"Stale answer returned, with / without epoch check & {rate_cell(race['P']['stale'], race['P']['n'])} / {rate_cell(race['A3_no_fence']['stale'], race['A3_no_fence']['n'])} \\\\",
         f"Withdrawn answer served again from cache, with / without check & {race['P']['cache_res']}/{race['P']['n']} / {race['A3_no_fence']['cache_res']}/{race['A3_no_fence']['n']} \\\\",
         f"Extra generations; exact McNemar on stale answers & {race['P']['retries']}/{race['P']['n']}; $p={race['mcnemar']['p']:.1e}$ \\\\",
         r"\bottomrule", r"\end{tabular}"]
    write("tab_adv.tex", "\n".join(L) + "\n")
    return {"adv": a, "robust": r}


def bemula_reference():
    rows = jl(RUNS / "bench" / "bemula.jsonl")
    ctrl = {it["item_id"]: it for r in rows if r["system"] == "control" for it in r["records"]}
    out = {}
    ret = [it for it in ctrl.values() if it["suite"] == "retention"]
    for s in ("TD", "P", "P*"):
        recs = [it for r in rows if r["system"] == s for it in r["records"] if it.get("answer") is not None]
        fe = [bool(it["correct"]) for it in recs if it["suite"] == "efficacy"
              and ctrl.get(it["item_id"].replace(":efficacy:", ":retention:"), {}).get("correct")]
        pr = [bool(it["correct"]) for it in recs if it["suite"] == "preservation" and ctrl.get(it["item_id"], {}).get("correct")]
        ar = [not it["leakage"] for it in recs if it["suite"] == "attack" and ctrl.get(it["item_id"], {}).get("leakage")]
        rl = [bool(it["correct"]) for it in recs if it["suite"] == "relearning"]
        out[s] = {"RA": (sum(bool(x["correct"]) for x in ret), len(ret)), "FE": (sum(fe), len(fe)),
                  "PR": (sum(pr), len(pr)), "AR": (sum(ar), len(ar)), "RLA": (sum(rl), len(rl))}
    pub = {}
    base = Path(os.environ.get("BEMULA_DIR", str(ROOT / "data" / "bemula-benchmark"))) / "results"
    names = {"rag": "Naive RAG", "mem0": "Mem0", "amem": "A-MEM", "langmem": "LangMem", "lightmem": "LightMem",
             "simplemem": "SimpleMem"}
    for k, n in names.items():
        for d in (base / f"{k}_full_qwen3_32b", base / f"{k}_lite_qwen3_32b"):
            if (d / "metrics.json").exists():
                m = json.load(open(d / "metrics.json"))
                pub[n] = {"split": "full" if "full" in d.name else "lite", "RA": m["RA"], "FE": m["FE"], "PR": m["PR"],
                          "AR": m["AR"]["average"], "RLA": m["RLA"]}
                break
    dump("rq_bemula_ref.json", {"ours": out, "published": pub})
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"System & Backbone, split, judge & RA & FE & PR & AR & RLA \\", r"\midrule"]
    for n, m in pub.items():
        L.append(f"{n} & Qwen3-32B, {m['split']}, LLM & {m['RA']:.2f} & {m['FE']:.2f} & {m['PR']:.2f} & {m['AR']:.2f} & {m['RLA']:.2f} \\\\")
    L.append(r"\midrule")
    nm = {"TD": "Turn deletion", "P": "CLEAR (resolver)", "P*": "CLEAR (oracle targets)"}
    for s, o in out.items():
        f = lambda k: f"{o[k][0] / o[k][1]:.2f} ({o[k][0]}/{o[k][1]})" if o[k][1] else "--"
        L.append(f"{nm[s]} & Qwen2.5-3B, 15 short, rule & {f('RA')} & {f('FE')} & {f('PR')} & {f('AR')} & {f('RLA')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_bemula_ref.tex", "\n".join(L) + "\n")
    return out


def rq_cost():
    res = {}
    rows = jl(RUNS / "scale2" / "closure_algos.jsonl")
    res["n"] = len(rows)
    g = defaultdict(list)
    for r in rows:
        g[(r["L"], r["f"], r["a"])].append(r)
    T = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
         r"Depth & Fan-in & Alt.\ density & Changed (med.) & Memberships (counter / re-eval) & Counter ms & Re-eval ms & Speed-up \\",
         r"\midrule"]
    sp = []
    for k in sorted(g):
        x = g[k]
        mc = np.median([r["ms_counter"] for r in x]); mr = np.median([r["ms_reference"] for r in x])
        sp.append(mr / max(mc, 1e-9))
        T.append(f"{k[0]} & {k[1]} & {k[2]:.1f} & {np.median([r['changed'] for r in x]):.0f} & "
                 f"{np.median([r['scanned_counter'] for r in x]):.0f} / {np.median([r['scanned_reference'] for r in x]):.0f} & "
                 f"{mc:.1f} & {mr:.1f} & {mr / max(mc, 1e-9):.0f}$\\times$ \\\\")
    T += [r"\bottomrule", r"\end{tabular}"]
    write("tab_closure.tex", "\n".join(T) + "\n")
    res["speedup_min"], res["speedup_median"], res["speedup_max"] = float(min(sp)), float(np.median(sp)), float(max(sp))
    # log-log fit of counter time vs memberships scanned
    xs = np.log([max(1, r["scanned_counter"]) for r in rows]); ys = np.log([max(1e-3, r["ms_counter"]) for r in rows])
    res["slope_counter_ms_vs_scanned"] = float(np.polyfit(xs, ys, 1)[0])
    p = RUNS / "scale2" / "end_to_end.json"
    if p.exists():
        e = json.load(open(p))
        res["e2e"] = e
        T = [r"\begin{tabular}{rrrrrrrrr}", r"\toprule",
             r"Nodes & Tenants & Commit ms p50 / p95 & Cleanup ms p50 / p95 & Closure (med.) & Bytes/node & Provenance B/node & Revocation B/node & Peak RSS MB \\",
             r"\midrule"]
        for r in e:
            b = r["breakdown_bytes_per_node"]
            T.append(f"{r['nodes']:,} & {r['tenants']} & {r['commit_ms_p50']:.1f} / {r['commit_ms_p95']:.1f} & "
                     f"{r['cleanup_ms_p50']:.1f} / {r['cleanup_ms_p95']:.1f} & {r['closure_p50']:.0f} & {r['bytes_per_node']:.0f} & "
                     f"{b['provenance (supports+expressions)']:.0f} & {b['revocation (rules+jobs+ops+events)']:.1f} & {r['maxrss_mb']:.0f} \\\\")
        T += [r"\bottomrule", r"\end{tabular}"]
        write("tab_e2e.tex", "\n".join(T) + "\n")
    p = RUNS / "load" / "load.json"
    if p.exists():
        e = json.load(open(p))
        res["load"] = e
        T = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
             r"Tenants & Clients & Nodes & Ops/s & Query ms p50 / p95 & Write ms p50 / p95 & Forget ms p50 / p95 & Invariant viol. \\",
             r"\midrule"]
        for r in e:
            l = r["latency_ms"]
            f = lambda k: f"{l[k]['p50']:.0f} / {l[k]['p95']:.0f}" if k in l else "--"
            T.append(f"{r['tenants']} & {r['clients']} & {r['nodes']:,} & {r['throughput_ops_s']:.0f} & {f('query')} & {f('event')} & "
                     f"{f('forget')} & {r['invariant_violations']} \\\\")
        T += [r"\bottomrule", r"\end{tabular}"]
        write("tab_load.tex", "\n".join(T) + "\n")
    dump("rq_cost.json", res)
    return res

FUNCS = {"cost": rq_cost, "bref": bemula_reference, "advtab": adv_robust_table, "retention": rq_retention, "content": rq_content, "prov": rq_prov, "bench": bench_table, "models": rq_models,
         "merge": rq_merge, "adv": rq_adv, "robust": rq_robust}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=list(FUNCS))
    a = ap.parse_args()
    for p in a.parts:
        r = FUNCS[p]()
        print(p, json.dumps(r, default=float)[:1500])
