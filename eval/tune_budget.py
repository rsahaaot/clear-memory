"""Tune utility weights on the two development conversations only (budget 50%, seeds 11 and 22).
The selected weights are then evaluated once on the test conversations (run_budget --weights)."""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys

import numpy as np

from eval.common import RUNS, write_json


def main():
    grid = list(itertools.product([0.1, 0.25, 0.4], [0.1, 0.2, 0.4], [0.0, 0.2], [0.0, 0.15, 0.3]))
    res = []
    for i, (wr, wf, wd, wn) in enumerate(grid):
        w = {"w_r": wr, "w_f": wf, "w_s": 0.35, "w_d": wd, "w_n": wn}
        out = f"e2tune/g{i}"
        subprocess.run([sys.executable, "-m", "eval.run_budget", "--dev", "--seeds", "11", "22", "--budgets", "0.5",
                        "--out", out, "--weights", json.dumps(w), "--tmp", "/tmp/clear-tune"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = [json.loads(l) for l in open(RUNS / out / "budget.jsonl")]
        cov = {p: float(np.mean(np.concatenate([r["coverage"] for r in rows if r["policy"] == p and r["config"] == "full"])))
               for p in ("utility", "lru", "fifo", "decay")}
        res.append({"weights": w, **cov})
        print(i, w, round(cov["utility"], 4), "lru", round(cov["lru"], 4), flush=True)
    best = max(res, key=lambda r: r["utility"])
    write_json(RUNS / "e2tune" / "tuning.json", {"grid": res, "best": best})
    print("BEST", best)


if __name__ == "__main__":
    main()
