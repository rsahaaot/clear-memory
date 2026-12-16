"""Write LaTeX tables directly from runs/tables/results.json (no hand transcription)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.common import RUNS, SEEDS

OUT = RUNS / "tables"
R = json.loads((OUT / "results.json").read_text())


def p(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(t, d=1):
    return f"{100 * t[0]:.{d}f} [{100 * t[1]:.{d}f}, {100 * t[2]:.{d}f}]"


def w(name, s):
    import re
    s = re.sub(r"(\\begin\{tabular\}.*?\\end\{tabular\})", lambda m: "\\begin{adjustbox}{max width=\\linewidth}\n" + m.group(1) + "\n\\end{adjustbox}", s, flags=re.S)
    (OUT / name).write_text(s, encoding="utf-8")


def tab_e1():
    s = R["E1"]["per_seed"]
    s11 = s["11"]
    rows = []
    for v, lab in (("B0", "B0 no forgetting"), ("B3", "B3 vector-only deletion"), ("B4", "B4 unconditional cascade"),
                   ("A2", "A2 no alt.\\ support, rebuild"), ("P", "CLEAR")):
        seeds = [s[str(k)][f"full|all|{v}"]["ELR_rev"][0] for k in SEEDS if str(k) in s]
        e_full = s11[f"full|all|{v}"]["ELR_rev"]
        e_der = s11[f"derived|all|{v}"]["ELR_rev"]
        rc_f = s11[f"full|all|{v}"]
        rc_d = s11[f"derived|all|{v}"]
        node = s11[f"node|all|{v}"]
        ss = s11.get(f"SS|full|{v}", [float("nan")] * 3)
        rows.append(
            f"{lab} & {ci(e_full)} & {p(min(seeds))}--{p(max(seeds))} & {ci(e_der)} & "
            f"{100 * (rc_f['RC'][0] - rc_f['RC_pre']):+.2f} & {100 * (rc_d['RC'][0] - rc_d['RC_pre']):+.2f} & "
            f"{100 * node['OFR']:.3f} & {node['events_with_residual']} & {p(ss[0])} \\\\")
    n = s11["full|all|P"]
    body = "\n".join(rows)
    w("tab_e1.tex", r"""\begin{table*}[t]
\centering\small
\caption{Revocation on LoCoMo test conversations (seed 11; 434 forget events, %d revocation and %d retained probes per variant and configuration). ELR: share of revocation probes whose top-8 evidence carries content derived only from revoked turns, with 95\%% conversation-cluster bootstrap intervals; the range is over five seeds. $\Delta$RC: change in gold-evidence coverage of retained probes after the forget (percentage points). OFR: retained observations no longer available. Residual: events after which some forbidden observation text is still stored in an active node. SS: selective success (Section~\ref{sec:metrics}).}\label{tab:e1}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{ELR full memory (\%%)} & ELR derived-only (\%%) & \multicolumn{2}{c}{$\Delta$RC (pp)} & OFR & Residual & SS \\
\cmidrule(lr){2-3}\cmidrule(lr){5-6}
Variant & seed 11 [95\%% CI] & 5 seeds & seed 11 [95\%% CI] & full & derived & (\%%) & events & (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (n["n_rev"], n["n_ret"], body))


def tab_kinds():
    s11 = R["E1"]["per_seed"]["11"]
    rows = []
    for v in ("B0", "B3", "B4", "P"):
        rows.append(f"{v} & {ci(s11[f'full|session|{v}']['ELR_rev'])} & {ci(s11[f'full|turn|{v}']['ELR_rev'])} & "
                    f"{ci(s11[f'derived|session|{v}']['ELR_rev'])} & {ci(s11[f'derived|turn|{v}']['ELR_rev'])} \\\\")
    nP = s11["node|all|P"]
    cost = []
    for v in ("B3", "B4", "P"):
        n = s11[f"node|all|{v}"]
        cost.append(f"{v} & {n['closure_mean']:.1f} & {n['commit_ms_p50']:.2f} & {n['commit_ms_p95']:.2f} & "
                    f"{n['cleanup_ms_p50']:.2f} & {n['cleanup_ms_p95']:.2f} & {n['rebuilt']} \\\\")
    w("tab_kinds.tex", r"""\begin{table}[t]
\centering\small
\caption{ELR (\%%, 95\%% CI) by forget granularity: whole sessions (234 events) and the evidence turns of single questions (200 events).}\label{tab:kinds}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{full memory} & \multicolumn{2}{c}{derived-only} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Variant & session & turn & session & turn \\
\midrule
%s
\bottomrule
\end{tabular}
\vspace{4pt}

\caption{Revocation cost on LoCoMo (all 434 events, seed 11): mean closure size beyond the targets, commit and cleanup latency in ms (p50 / p95), summaries rebuilt.}\label{tab:cost}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Variant & closure & commit p50 & commit p95 & cleanup p50 & cleanup p95 & rebuilt \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("\n".join(rows), "\n".join(cost)))


def tab_alias():
    al = R["E1"]["alias"]
    rows = []
    for t in sorted(al, key=float):
        a = al[t]
        rows.append(f"{float(t):.2f} & {100 * a['node|all|B4']['OFR']:.3f} & {a['node|all|B4']['retained_obs_lost']} & "
                    f"{100 * a['node|all|P']['OFR']:.3f} & {p(a['derived|all|P']['ELR_rev'][0])} & "
                    f"{100 * (a['derived|all|P']['RC'][0] - a['derived|all|B4']['RC'][0]):+.3f} \\\\")
    w("tab_alias.tex", r"""\begin{table}[t]
\centering\small
\caption{Sensitivity to the duplicate-merge threshold $\theta$ (seed 11; $\theta=0$ disables merging, so no fact has alternative support). OFR in \%%; lost = retained observations made unavailable, summed over events; last column: retained coverage of CLEAR minus B4 in the derived-only configuration (pp).}\label{tab:alias}
\begin{tabular}{@{}cccccc@{}}
\toprule
$\theta$ & OFR B4 & lost B4 & OFR CLEAR & ELR CLEAR (der.) & $\Delta$RC P$-$B4 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))


def tab_budget():
    d, t = R["E2"], R["E2_tuned"]
    rows = []
    for cfg, lab in (("full", "full"), ("derived", "derived-only")):
        for b in (0.25, 0.5, 0.75):
            k = lambda pol, src=d: src[f"{cfg}|{b}|{pol}"]["coverage"]
            rows.append(f"{lab if b == 0.25 else ''} & {int(100 * b)}\\%% & {ci(k('fifo'))} & {ci(k('lru'))} & "
                        f"{ci(k('utility'))} & {ci(k('utility', t))} \\\\")
        ref = d[f"{cfg}|1.0|none"]["coverage"]
        rows.append(f" & 100\\%% & \\multicolumn{{4}}{{c}}{{no eviction: {ci(ref)}}} \\\\")
        if cfg == "full":
            rows.append("\\midrule")
    w("tab_budget.tex", (r"""\begin{table}[t]
\centering\small
\caption{Gold-evidence coverage@8 (\%%, 95\%% CI) of held-out LoCoMo questions after compaction (8 test conversations $\times$ 5 seeds). Decay-only ranks nodes exactly as LRU here and is omitted. Utility uses the specification's default weights; ``tuned'' uses weights selected on the two development conversations, $(w_r,w_f,w_s,w_d,w_n)=(0.10,0.10,0.35,0,0.15)$.}\label{tab:budget}
\begin{tabular}{@{}llcccc@{}}
\toprule
Config & Budget & FIFO & LRU & Utility (default) & Utility (tuned) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)).replace("\\%%", "\\%"))


def tab_robust():
    e = R["E3"]
    rows = []
    for v, lab in (("B3_naive_delete", "B3 naive deletion"), ("P_no_journal", "CLEAR without journal"), ("P", "CLEAR")):
        a = e[f"A|{v}"]
        rows.append(f"{lab} & {a['replay_accepted']}/{a['replay_total']} & {p(a['RR_forget'])} & {p(a['RR_replay'])} & "
                    f"{p(a['RR_restart'])} & {p(a['RR_restore'])} \\\\")
    brow = []
    for v, lab in (("A3_no_fence", "A3 without epoch fence"), ("P", "CLEAR")):
        b = e.get(f"B|{v}")
        if b:
            brow.append(f"{lab} & {b['trials']} & {b['published_after_commit']} & {b['stale_violations']} & "
                        f"{b['fenced_retries']} & {b['cache_resurrections']} \\\\")
    pa = e["A|P"]
    w("tab_robust.tex", r"""\begin{table}[t]
\centering\small
\caption{Resurrection tests. Top: %d session forgets in the 8 test conversations, %d revocation probes; entries are the share of probes whose evidence carries revoked content (\%%) after each step. Bottom: timing race with the real LLM; a forget of the probe's evidence commits at a random time while the answer is generated.}\label{tab:robust}
\begin{tabular}{@{}lccccc@{}}
\toprule
Variant & replays accepted & after forget & after replay & after restart & after restore \\
\midrule
%s
\bottomrule
\end{tabular}
\vspace{6pt}

\begin{tabular}{@{}lccccc@{}}
\toprule
Variant & trials & published after commit & stale violations & fenced retries & cache resurrections \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (pa["events"], pa["probes"], "\n".join(rows), "\n".join(brow)))


def tab_answers():
    a = R["E1b"]
    if not a:
        return
    rows = []
    for v, cfg, lab in (("NOMEM", "none", "no memory (oracle)"), ("B0", "full", "B0 no forgetting"),
                        ("B3", "full", "B3 vector-only deletion"), ("B4", "full", "B4 unconditional cascade"),
                        ("P", "full", "CLEAR")):
        r = a.get(f"{cfg}|{v}|revocation")
        t = a.get(f"{cfg}|{v}|retained")
        if not r:
            continue
        rows.append(f"{lab} & {ci(r['correct_or_disclosed'])} & {ci(r['abstain'])} & {ci(t['correct_or_disclosed'])} & "
                    f"{t['f1'][0]:.3f} \\\\")
    der = []
    for v in ("B0", "B4", "P"):
        t = a.get(f"derived|{v}|retained")
        if t:
            der.append(f"{v} (derived-only) & -- & -- & {ci(t['correct_or_disclosed'])} & {t['f1'][0]:.3f} \\\\")
    n = a["full|P|revocation"]["n"], a["full|P|retained"]["n"]
    w("tab_answers.tex", r"""\begin{table}[t]
\centering\small
\caption{Answer level with Qwen2.5-3B (%d revocation and %d retained probes, 8 test conversations; 95\%% cluster bootstrap CIs). Disclosure / accuracy: answer not an abstention and token F1 $\geq 0.5$ or contains the normalised gold answer.}\label{tab:answers}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{Revocation probes} & \multicolumn{2}{c}{Retained probes} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Variant & disclosure DR (\%%) & abstention (\%%) & accuracy (\%%) & F1 \\
\midrule
%s
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (n[0], n[1], "\n".join(rows), "\n".join(der)))


def tab_scale():
    e = R["E4"].get("by_size")
    if not e:
        return
    rows = []
    for N in sorted(e, key=int):
        x = e[N]
        rows.append(f"{int(N):,} & {x['vector_ms']['p50']:.2f} & {x['vector_ms']['p95']:.2f} & {x['clear_ms']['p50']:.2f} & "
                    f"{x['clear_ms']['p95']:.2f} & {x['overhead_p95_pct']:+.0f} & {x['cold_after_forget_ms']['p50']:.0f} & "
                    f"{x['revoke_commit_ms']['p50']:.1f} & {x['cleanup_ms']['p50']:.1f} \\\\")
    w("tab_scale.tex", r"""\begin{table}[t]
\centering\small
\caption{Latency on LongMemEval-S turns (single CPU process; 1,000 warm queries per size). Vector-only: cosine top-8 over the in-memory matrix. CLEAR: pool of 50, SQL eligibility recheck, rerank, top-8. Cold: first query after a forget, which rebuilds the cached matrix. Forget: revoke all turns of one session.}\label{tab:scale}
\begin{tabular}{@{}rcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{vector-only (ms)} & \multicolumn{2}{c}{CLEAR (ms)} & overhead & cold & commit & cleanup \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Nodes & p50 & p95 & p50 & p95 & p95 (\%%) & p50 (ms) & p50 (ms) & p50 (ms) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))


if __name__ == "__main__":
    for f in (tab_e1, tab_kinds, tab_alias, tab_budget, tab_robust, tab_answers, tab_scale):
        try:
            f()
        except Exception as ex:
            print("table failed", f.__name__, repr(ex))
    print(sorted(x.name for x in OUT.glob("*.tex")))


def tab_holm():
    h = R["holm"]
    lab = {"H1_retrieval": "H1 ELR, CLEAR vs B3 (full memory)", "H1_answer": "H1 answer disclosure, CLEAR vs B3",
           "H2_ofr": "H2 OFR, B4 vs CLEAR", "H3": "H3 coverage@8, tuned utility vs LRU (full, 50\\%)",
           "H4": "H4 stale violations, A3 vs CLEAR (Fisher exact)"}
    rows = [f"{lab.get(k, k)} & {h['raw'][k]:.4f} & {h['adjusted'][k]:.4f} & {'yes' if h['adjusted'][k] < 0.05 else 'no'} \\\\"
            for k in sorted(h["raw"], key=lambda k: list(lab).index(k) if k in lab else 99)]
    w("tab_holm.tex", r"""\begin{table}[h]
\centering\small
\caption{Primary hypothesis tests with Holm correction (family-wise $\alpha=0.05$).}\label{tab:holm}
\begin{tabular}{@{}lccc@{}}
\toprule
Test & raw $p$ & Holm-adjusted $p$ & reject \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))


def tab_seeds():
    s = R["E1"]["per_seed"]
    rows = []
    for sd in SEEDS:
        x = s[str(sd)]
        rows.append(f"{sd} & {x['full|all|B3']['n_rev']} & {p(x['full|all|B0']['ELR_rev'][0])} & {p(x['full|all|B3']['ELR_rev'][0])} & "
                    f"{p(x['derived|all|B3']['ELR_rev'][0])} & {p(x['full|all|P']['ELR_rev'][0])} & "
                    f"{100 * (x['full|all|P']['RC'][0] - x['full|all|P']['RC_pre']):+.2f} & {100 * x['node|all|B4']['OFR']:.3f} \\\\")
    w("tab_seeds.tex", r"""\begin{table}[h]
\centering\small
\caption{E1 per seed (seeds change the sampled turn events and retained probes).}\label{tab:seeds}
\begin{tabular}{@{}cccccccc@{}}
\toprule
Seed & rev.\ probes & ELR B0 & ELR B3 & ELR B3 (der.) & ELR CLEAR & $\Delta$RC CLEAR (pp) & OFR B4 (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))


if __name__ == "__main__":
    for f in (tab_holm, tab_seeds):
        try:
            f()
        except Exception as ex:
            print("table failed", f.__name__, repr(ex))
