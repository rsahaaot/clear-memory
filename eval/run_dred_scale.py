"""Derivation work caused by one forget as alternative support grows.

Layered provenance DAGs as in run_closure_scale.py (N sources, L derived levels with
N * 0.5**l nodes, fan-in f, 1 + Poisson(a) support groups per derived node; the first
group is drawn from a locality window, the others anywhere in the level below).  Each
derived node serves the expression of group 0, and a membership pins the expression
its parent served when the child was derived (group 0).

For random forgets of k sources the script counts, per forget:
  affected     derived nodes with a forgotten source in their lineage
  dred_calls   nodes that DRed over-deletes and must rederive (still supported);
               each is one derivation call inside the commit
  switched     nodes that CLEAR keeps serving by switching to an alive expression
               (no derivation call)
  rebuild      supported nodes CLEAR leaves without an alive expression; rebuilt
               after the commit by the cleanup job
  removed      nodes that lost all support (same for every correct method)
Output: runs/dbbase/dred_scale.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.common import RUNS  # noqa: E402


def build(N, L, f, a, seed, r=0.5, window=64):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    levels = [list(range(N))]
    groups = {}            # node -> list of groups, each a list of parents
    nxt = N
    for lvl in range(1, L + 1):
        below = levels[-1]
        n = max(1, int(N * r ** lvl))
        ids = list(range(nxt, nxt + n))
        nxt += n
        for i, nid in enumerate(ids):
            centre = int(i / n * len(below))
            gs = []
            for gid in range(1 + int(nrng.poisson(a))):
                lo = max(0, centre - window) if gid == 0 else rng.randrange(len(below))
                pool = below[lo:lo + 2 * window] or below
                gs.append(rng.sample(pool, min(f, len(pool))))
            groups[nid] = gs
        levels.append(ids)
    return levels, groups


def forget(levels, groups, F):
    N = len(levels[0])
    rec, casc, served = {}, {}, {}
    for s in levels[0]:
        rec[s] = casc[s] = s not in F
        served[s] = 0 if s not in F else None
    out = dict(affected=0, dred_calls=0, switched=0, rebuild=0, removed=0)
    for lvl in levels[1:]:
        for n in lvl:
            gs = groups[n]
            rec[n] = any(all(rec[p] for p in g) for g in gs)
            casc[n] = all(casc[p] for g in gs for p in g)
            # pinned expressions: parent must still serve expression 0 (derived) or be alive (source)
            ok = [k for k, g in enumerate(gs) if all((served[p] == 0) if p >= N else served[p] is not None
                                                     for p in g)]
            served[n] = 0 if 0 in ok else (ok[0] if ok else None)
            if not casc[n]:
                out["affected"] += 1
                if rec[n]:
                    out["dred_calls"] += 1
                    if served[n] is None:
                        out["rebuild"] += 1
                    elif served[n] != 0:
                        out["switched"] += 1
                else:
                    out["removed"] += 1
    return out


def run(args):
    out = RUNS / "dbbase"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dred_scale.jsonl", "w") as fo:
        for a in (0.0, 0.5, 1.0, 1.5, 2.0):
            levels, groups = build(args.N, args.L, args.f, a, args.seed)
            rng = random.Random(args.seed + 1)
            for k in (1, 5, 25):
                for rep in range(args.reps):
                    F = set(rng.sample(levels[0], k))
                    r = forget(levels, groups, F)
                    fo.write(json.dumps(dict(a=a, k=k, rep=rep, N=args.N, L=args.L, f=args.f, **r)) + "\n")
            print("a", a, "done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=20000)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--f", type=int, default=4)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=11)
    run(ap.parse_args())
