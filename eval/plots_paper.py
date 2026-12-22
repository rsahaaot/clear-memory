"""Black-and-white result graphs for the manuscript, built from runs/report/*.json and raw run files.

Series are told apart by marker shape, line style and hatching, never by colour, so the
figures survive grayscale printing; every series is also labelled in a legend or directly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "runs" / "report"
FIG = Path(__import__("os").environ.get("CLEAR_FIG_DIR", str(ROOT / "paper" / "figs")))

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
GRID = dict(color="0.85", linewidth=0.5)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def pc(k, n):
    lo, hi = wilson(k, n)
    p = k / n
    return 100 * p, 100 * (p - lo), 100 * (hi - p)


def load(name):
    return json.load(open(REP / name))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    fig.savefig(FIG / (Path(name).stem + ".png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- RQ1
def _ebar(ax, x, v, **kw):
    ax.errorbar(x, [a for a, _, _ in v], yerr=[[b for _, b, _ in v], [c for _, _, c in v]], color="black",
                capsize=2.5, elinewidth=0.6, capthick=0.6, ms=4.5, **kw)


def prov_sensitivity():
    r = {x["map"]: x for x in load("rq_prov.json")["rows"]}
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    xs = [0, 10, 40]
    for kind, label, ls, mk in (("missing", "gold links, edges dropped", "-", "o"),
                                ("wrong", "gold links, edges rewired", "--", "s")):
        keys = ["oracle", f"{kind}0.1", f"{kind}0.4"]
        _ebar(ax, xs, [pc(*r[k]["full"]) for k in keys], ls=ls, marker=mk,
              mfc="white" if kind == "wrong" else "black", label=label)
    y = pc(*r["top1"]["full"])[0]
    ax.axhline(y, color="0.35", ls=":", lw=1.0, label="automatic links (top-1 similarity)")
    ax.set_xlabel("corrupted provenance edges (%)")
    ax.set_ylabel("leaking probes (%)")
    ax.set_xticks(xs)
    ax.set_xlim(-3, 43)
    ax.set_ylim(-2, 55)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", handlelength=2.4)
    save(fig, "fig_prov_sens.pdf")


# ---------------------------------------------------------------- RQ2
def content():
    rows = load("rq_content.json")["rows"]
    names = {"B4": "Cascade", "A2": "Cascade\n+ rebuild", "D": "State-level", "P": "CLEAR"}
    order = ["B4", "A2", "D", "P"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw=dict(wspace=0.28))
    x = np.arange(len(order))
    w = 0.34
    styles = (("pending", "cleanup pending", None, "0.4"), ("after", "cleanup finished", "////", "white"))
    for i, (phase, lab, hatch, fc) in enumerate(styles):
        vals, ev = [], []
        for v in order:
            rr = next(r for r in rows if r["variant"] == v and r["phase"] == phase)
            vals.append(pc(rr["full"]["k"], rr["full"]["n"]))
            ev.append(100 * rr.get("events_withdrawn_summary", 0) / rr["events"])
        xi = x + (i - 0.5) * w
        a1.bar(xi, [a for a, _, _ in vals], w, color=fc, edgecolor="black", linewidth=0.6, hatch=hatch, label=lab)
        a1.errorbar(xi, [a for a, _, _ in vals], yerr=[[b for _, b, _ in vals], [c for _, _, c in vals]],
                    fmt="none", ecolor="black", elinewidth=0.6, capsize=2.5, capthick=0.6)
        a2.bar(xi, ev, w, color=fc, edgecolor="black", linewidth=0.6, hatch=hatch)
        for xx, a, (_, _, hi) in zip(xi, [a for a, _, _ in vals], vals):
            if a == 0:
                a1.text(xx, hi + 0.12, "0", ha="center", va="bottom", fontsize=6.8)
        for xx, e in zip(xi, ev):
            if e == 0:
                a2.text(xx, 0.4, "0", ha="center", va="bottom", fontsize=6.8)
    a1.set_ylabel("leaking probes (%)")
    a1.set_title("(a) withdrawn content retrieved", loc="left")
    a1.set_ylim(0, 5)
    a2.set_ylabel("affected events (%)")
    a2.set_title("(b) withdrawn wording in digests", loc="left")
    a2.set_ylim(0, 20)
    a2.set_yticks([0, 5, 10, 15, 20])
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels([names[v] for v in order])
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
    fig.legend(*a1.get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_content.pdf")


# ---------------------------------------------------------------- RQ3
def bench():
    me = load("rq_meme.json")
    be = load("rq_bemula.json")
    groups = [("MEME\nvalue in context", lambda s: me[s]["ctx"]),
              ("MEME\nvalue in answer", lambda s: me[s]["ans"] if me[s]["ans"][1] else None),
              ("Bemula efficacy\ntarget in context", lambda s: (be[s]["efficacy"]["ctx_leak"], be[s]["efficacy"]["n"])),
              ("Bemula attacks\ntarget in context", lambda s: (be[s]["attack"]["ctx_leak"], be[s]["attack"]["n"]))]
    systems = [("TD", "turn deletion", "white", "...."), ("P", "CLEAR, resolver targets", "0.6", None),
               ("P*", "CLEAR, oracle targets", "0.15", None)]
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    x = np.arange(len(groups))
    w = 0.25
    for i, (s, lab, fc, hatch) in enumerate(systems):
        xs, ys, el, eh = [], [], [], []
        for j, g in enumerate(groups):
            v = g[1](s)
            if v is None:
                continue
            a, b, c = pc(*v)
            xs.append(x[j] + (i - 1) * w)
            ys.append(a)
            el.append(b)
            eh.append(c)
        ax.bar(xs, ys, w, color=fc, edgecolor="black", linewidth=0.6, hatch=hatch, label=lab)
        ax.errorbar(xs, ys, yerr=[el, eh], fmt="none", ecolor="black", elinewidth=0.6, capsize=2.5, capthick=0.6)
    for j, key in ((2, "retention"), (3, "attack")):
        c = be["control"][key]
        y = 100 * c["ctx_leak"] / c["n"]
        ax.plot([x[j] - 1.7 * w, x[j] + 1.7 * w], [y, y], color="black", ls="--", lw=1.0)
    ax.plot([], [], color="black", ls="--", lw=1.0, label="no forgetting (control dialogue)")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("items exposing the value (%)")
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, 90)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    h = h[1:] + h[:1]
    l = l[1:] + l[:1]
    fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.53, 0.98),
               columnspacing=1.4, handlelength=2.0)
    save(fig, "fig_bench.pdf")


# ---------------------------------------------------------------- RQ4
def models():
    m = load("rq_models.json")
    order = [("qwen2.5:0.5b", 0.5), ("qwen2.5:1.5b", 1.5), ("qwen2.5:3b", 3.0)]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for s, lab, ls, mk, mfc in (("TD", "turn deletion", "--", "s", "white"), ("P", "CLEAR", "-", "o", "black")):
        _ebar(ax, [b for _, b in order], [pc(*m[k][s]["cond"]) for k, _ in order], ls=ls, marker=mk, mfc=mfc,
              label=lab)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.5, 3.0])
    ax.set_xticklabels(["0.5B", "1.5B", "3B"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 3.8)
    ax.set_xlabel("answering model (Qwen2.5)")
    ax.set_ylabel("value in answer (%)")
    ax.set_ylim(-3, 105)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=2.4)
    save(fig, "fig_models.pdf")


# ---------------------------------------------------------------- RQ8
def scale():
    rows = [json.loads(l) for l in open(ROOT / "runs" / "scale2" / "closure_algos.jsonl")]
    e2e = json.load(open(ROOT / "runs" / "scale2" / "end_to_end.json"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.3))
    a1.scatter([r["scanned_reference"] for r in rows], [r["ms_reference"] for r in rows], s=10, marker="^",
               facecolors="white", edgecolors="black", linewidths=0.5, label="re-evaluation closure")
    a1.scatter([r["scanned_counter"] for r in rows], [r["ms_counter"] for r in rows], s=8, marker="o",
               color="black", linewidths=0, label="counter-based closure")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("memberships scanned")
    a1.set_ylabel("closure time (ms)")
    a1.set_title("(a) closure cost, 486 revocations", loc="left")
    a1.grid(**GRID)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, loc="lower right", markerscale=1.4, handletextpad=0.3, borderaxespad=0.2)
    for t, mk, mfc in ((1, "o", "black"), (16, "s", "white")):
        rr = sorted([r for r in e2e if r["tenants"] == t], key=lambda r: r["nodes"])
        n = [r["nodes"] for r in rr]
        a2.plot(n, [r["commit_ms_p50"] for r in rr], color="black", ls="-", marker=mk, mfc=mfc, ms=4.5)
        a2.plot(n, [r["commit_ms_p95"] for r in rr], color="black", ls=":", marker=mk, mfc=mfc, ms=4.5)
    from matplotlib.lines import Line2D
    stat = [Line2D([], [], color="black", ls="-"), Line2D([], [], color="black", ls=":")]
    ten = [Line2D([], [], color="black", ls="none", marker="o", mfc="black", ms=4.5),
           Line2D([], [], color="black", ls="none", marker="s", mfc="white", ms=4.5)]
    l1 = a2.legend(stat, ["median", "95th percentile"], frameon=False, loc="upper left", handlelength=2.2)
    a2.add_artist(l1)
    a2.legend(ten, ["1 tenant", "16 tenants"], frameon=False, loc="upper right")
    a2.set_xscale("log")
    a2.set_xticks([1e5, 3e5, 1e6])
    a2.set_xticklabels(["100k", "300k", "1M"])
    a2.minorticks_off()
    a2.set_xlim(8e4, 1.25e6)
    a2.set_xlabel("nodes in the store")
    a2.set_ylabel("commit latency (ms)")
    a2.set_ylim(0, 40)
    a2.set_yticks([0, 10, 20, 30, 40])
    a2.set_title("(b) end-to-end revocation commit", loc="left")
    a2.grid(axis="y", **GRID)
    a2.set_axisbelow(True)
    save(fig, "fig_scale.pdf")


# ---------------------------------------------------------------- derivation work vs density
def dred_density():
    rows = [json.loads(l) for l in open(ROOT / "runs" / "dbbase" / "dred_scale.jsonl")]
    dens = sorted({r["a"] for r in rows})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    k = 5
    series = (("dred_calls", "DRed: rederivations inside the commit", "-", "s", "black"),
              ("rebuild", "CLEAR: rebuilds after the commit", "--", "o", "white"),
              ("switched", "CLEAR: expression switches (no call)", ":", "^", "white"))
    for key, lab, ls, mk, mfc in series:
        ys = [np.mean([r[key] for r in rows if r["a"] == a and r["k"] == k]) for a in dens]
        xs = [a for a, y in zip(dens, ys) if y > 0]
        ys = [y for y in ys if y > 0]
        ax.plot(xs, ys, color="black", ls=ls, marker=mk, mfc=mfc, ms=4.5, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("alternative-support density $a$")
    ax.set_ylabel("nodes per forget (mean)")
    ax.set_xticks(dens)
    ax.set_ylim(0.15, 1e4)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", handlelength=2.4, fontsize=7)
    save(fig, "fig_dred.pdf")


if __name__ == "__main__":
    for f in (prov_sensitivity, content, bench, models, scale, dred_density):
        f()
        print("ok", f.__name__)
