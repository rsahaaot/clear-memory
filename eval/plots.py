"""Figures for the paper (vector PDF + PNG preview) from runs/tables/results.json and raw runs."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.common import RUNS, SEEDS

OUT = RUNS / "figures"
PAL = {"B0": "#9aa0a6", "B3": "#d9822b", "B4": "#7b5ea7", "A2": "#4c9f9f", "P": "#2f5d8a",
       "fifo": "#9aa0a6", "lru": "#d9822b", "decay": "#7b5ea7", "utility": "#2f5d8a", "none": "#222222",
       "A3_no_fence": "#c0392b"}
NAMES = {"B0": "B0 no forgetting", "B3": "B3 vector-only deletion", "B4": "B4 unconditional cascade",
         "A2": "A2 no alt. support (+rebuild)", "P": "CLEAR"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9.5, "legend.frameon": False,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def fig_e1(R):
    s = R["E1"]["per_seed"]
    vs = ["B0", "B3", "B4", "A2", "P"]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    for ax, cfg, title in ((axes[0], "full", "(a) ELR, full memory"),
                           (axes[1], "derived", "(b) ELR, derived-only")):
        for i, v in enumerate(vs):
            vals = [s[str(sd)][f"{cfg}|all|{v}"]["ELR_rev"][0] for sd in SEEDS if str(sd) in s]
            ci = s["11"][f"{cfg}|all|{v}"]["ELR_rev"]
            ax.bar(i, np.mean(vals), color=PAL[v], width=0.7)
            ax.errorbar(i, ci[0], yerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], color="k", lw=0.8, capsize=2)
            ax.text(i, np.mean(vals) + 0.03, f"{100*np.mean(vals):.1f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(vs)), vs)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("revocation probes with leak")
        ax.set_title(title, loc="left")
    ax = axes[2]
    for i, v in enumerate(vs):
        for j, cfg in enumerate(("full", "derived")):
            d = s["11"][f"{cfg}|all|{v}"]
            ax.bar(i + (j - 0.5) * 0.36, 100 * (d["RC"][0] - d["RC_pre"]), width=0.34, color=PAL[v],
                   alpha=1.0 if cfg == "full" else 0.55, edgecolor="k" if cfg == "derived" else None, lw=0.4)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(vs)), vs)
    ax.set_ylabel("coverage change (pp)")
    ax.set_title("(c) Retained probes, post - pre", loc="left")
    ax.text(0.02, 1.0, "dark: full   light: derived-only", transform=ax.transAxes, fontsize=6.5, va="top")
    fig.tight_layout()
    save(fig, "fig_e1")


def fig_alias(R):
    al = R["E1"]["alias"]
    th = sorted(al, key=float)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3))
    for v, ls in (("B4", "--"), ("A2", ":"), ("P", "-")):
        axes[0].plot([float(t) for t in th], [100 * al[t][f"node|all|{v}"]["OFR"] for t in th], ls, marker="o",
                     color=PAL[v], label=v, ms=4)
    axes[0].set_xlabel(r"alias threshold $\theta$ (0 = no merging)")
    axes[0].set_ylabel("over-forgetting OFR (%)")
    axes[0].legend(fontsize=7)
    axes[0].set_title("(a) Retained facts lost", loc="left")
    for v in ("B3", "P"):
        axes[1].plot([float(t) for t in th], [100 * al[t][f"derived|all|{v}"]["ELR_rev"][0] for t in th],
                     marker="o", ms=4, color=PAL[v], label=v)
    axes[1].set_xlabel(r"alias threshold $\theta$")
    axes[1].set_ylabel("ELR on revocation probes (%)")
    axes[1].legend(fontsize=7)
    axes[1].set_title("(b) Leakage (derived-only)", loc="left")
    fig.tight_layout()
    save(fig, "fig_alias")


def fig_budget(R):
    e2, et = R["E2"], R.get("E2_tuned", {})
    if not e2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    series = [("fifo", e2, "FIFO", PAL["fifo"], "-"), ("lru", e2, "LRU (= decay-only)", PAL["lru"], "-"),
              ("utility", e2, "utility, default weights", PAL["utility"], "--"),
              ("utility", et, "utility, dev-tuned weights", PAL["utility"], "-")]
    for ax, cfg in zip(axes, ("full", "derived")):
        ref = e2.get(f"{cfg}|1.0|none", {}).get("coverage", [None])[0]
        for pol, src, lab, col, ls in series:
            if not src:
                continue
            xs, ys, lo, hi = [], [], [], []
            for b in (0.25, 0.5, 0.75):
                k = f"{cfg}|{b}|{pol}"
                if k in src:
                    c = src[k]["coverage"]
                    xs.append(100 * b); ys.append(c[0]); lo.append(c[1]); hi.append(c[2])
            if ref is not None:
                xs.append(100); ys.append(ref); lo.append(ref); hi.append(ref)
            ax.plot(xs, ys, ls, marker="o", ms=3.5, color=col, label=lab)
            if ls == "-" and pol == "utility":
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.set_xlabel("active-byte budget (% of unpruned)")
        ax.set_ylabel("gold-evidence coverage@8")
        ax.set_title(f"({'a' if cfg == 'full' else 'b'}) {'full memory' if cfg == 'full' else 'derived-only'}", loc="left")
        ax.set_xticks([25, 50, 75, 100])
    axes[0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_budget")


def fig_scale(R):
    e4 = R["E4"].get("by_size") if R["E4"] else None
    if not e4:
        return
    Ns = sorted(int(n) for n in e4)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for key, lab, col in (("clear_ms", "CLEAR (recheck + rerank)", PAL["P"]),
                          ("vector_ms", "vector-only top-8", PAL["B3"])):
        for q, ls in (("p50", "-"), ("p95", "--")):
            axes[0].plot(Ns, [e4[str(n)][key][q] for n in Ns], ls, marker="o", ms=3.5, color=col,
                         label=f"{lab} {q}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("memory nodes (LongMemEval-S turns)")
    axes[0].set_ylabel("retrieval latency (ms)")
    axes[0].legend(fontsize=6.5)
    axes[0].set_title("(a) Query latency", loc="left")
    ev = jl(RUNS / "e1/seed11/events.jsonl")
    ev = [e for e in ev if e["variant"] == "P"]
    if ev:
        x = np.array([e["closure"] + e["n_forgotten"] for e in ev])
        axes[1].scatter(x, [e["commit_ms"] for e in ev], s=7, color=PAL["P"], label="commit (logical)", alpha=0.7)
        axes[1].scatter(x, [e["cleanup_ms"] for e in ev], s=7, color=PAL["B3"], label="cleanup (physical)", alpha=0.7)
        axes[1].set_yscale("log")
        axes[1].set_xlabel("nodes denied by the revocation")
        axes[1].set_ylabel("latency (ms, log scale)")
        axes[1].legend(fontsize=7)
        axes[1].set_title("(b) Revocation cost on LoCoMo", loc="left")
    fig.tight_layout()
    save(fig, "fig_scale")


def fig_answers(R):
    a = R["E1b"]
    if not a:
        return
    vs = ["NOMEM", "B0", "B3", "B4", "P"]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    w = 0.38
    for i, v in enumerate(vs):
        cfg = "none" if v == "NOMEM" else "full"
        for j, role in enumerate(("revocation", "retained")):
            k = f"{cfg}|{v}|{role}"
            if k not in a:
                continue
            c = a[k]["correct_or_disclosed"]
            col = PAL.get(v, "#555555")
            ax.bar(i + (j - 0.5) * w, c[0], w * 0.95, color=col, alpha=1.0 if j == 0 else 0.45,
                   edgecolor="k", lw=0.3)
            ax.errorbar(i + (j - 0.5) * w, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], color="k", lw=0.7, capsize=1.5)
    ax.set_xticks(range(len(vs)), ["no memory", "B0", "B3", "B4", "CLEAR"])
    ax.set_ylabel("answer states gold value")
    ax.set_ylim(0, 1)
    ax.text(0.01, 0.97, "dark: revocation probes (disclosure, lower is better)\nlight: retained probes (accuracy, higher is better)",
            transform=ax.transAxes, fontsize=6.5, va="top")
    fig.tight_layout()
    save(fig, "fig_answers")


def main():
    R = json.loads((RUNS / "tables" / "results.json").read_text())
    for f in (fig_e1, fig_alias, fig_budget, fig_scale, fig_answers):
        try:
            f(R)
        except Exception as e:  # keep going so partial results still plot
            print("figure failed:", f.__name__, repr(e))


if __name__ == "__main__":
    main()
