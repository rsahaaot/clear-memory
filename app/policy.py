"""Adaptive budget policy (SRS section 5).

U_i = w_r r_i + w_f f_i + w_s s_i + w_d d_i - w_n n_i  with
  r_i = exp(-age_i / tau),  f_i = min(1, log(1+hits)/log(1+F)),
  s_i = importance,         d_i = min(1, active_dependents/D),
  n_i = redundancy = max(0, max cosine to another active node).

Eviction greedily removes the node with the smallest shifted utility per
reclaimable byte, (U_i + w_n) / bytes_i, so that the ratio is non-negative,
skipping pinned and policy-protected nodes, and recomputing the dependent and
redundancy terms after every eviction.  If only protected nodes remain above
the budget the call reports infeasibility instead of dropping them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

DAY = 86400.0


@dataclass
class NodeStat:
    id: str
    bytes: int
    created: float
    accessed: Optional[float]
    hits: int
    importance: float
    pinned: bool
    dependents: int
    vector: Optional[np.ndarray]
    parents: list = field(default_factory=list)
    protected: bool = False


@dataclass
class Weights:
    w_r: float = 0.25
    w_f: float = 0.20
    w_s: float = 0.35
    w_d: float = 0.20
    w_n: float = 0.15
    tau_days: float = 30.0
    F: float = 20.0
    D: float = 10.0


def recency(age_s: float, tau_days: float) -> float:
    return math.exp(-max(0.0, age_s) / (tau_days * DAY))


def frequency(hits: int, F: float) -> float:
    return min(1.0, math.log1p(max(0, hits)) / math.log1p(F))


def utility(n: NodeStat, now: float, w: Weights, redundancy: float, dependents: Optional[int] = None) -> float:
    last = n.accessed if n.accessed is not None else n.created
    r = recency(now - last, w.tau_days)
    f = frequency(n.hits, w.F)
    s = min(1.0, max(0.0, n.importance))
    dep = n.dependents if dependents is None else dependents
    d = min(1.0, dep / w.D)
    nn = min(1.0, max(0.0, redundancy))
    return w.w_r * r + w.w_f * f + w.w_s * s + w.w_d * d - w.w_n * nn


def _nn_sim(V: np.ndarray, alive: np.ndarray, idx: Sequence[int], chunk: int = 2048) -> np.ndarray:
    """Max cosine of rows idx to any other alive row."""
    out = np.zeros(len(idx), dtype=np.float32)
    A = V[alive]
    alive_idx = np.flatnonzero(alive)
    if A.shape[0] <= 1:
        return out
    for s in range(0, len(idx), chunk):
        rows = np.asarray(idx[s:s + chunk])
        S = V[rows] @ A.T
        # exclude self
        pos = np.searchsorted(alive_idx, rows)
        for j, (r, p) in enumerate(zip(rows, pos)):
            if p < len(alive_idx) and alive_idx[p] == r:
                S[j, p] = -1.0
        out[s:s + chunk] = S.max(axis=1)
    return np.clip(out, 0.0, 1.0)


@dataclass
class EvictionResult:
    evicted: list
    utilities: dict
    start_bytes: int
    end_bytes: int
    feasible: bool


def select_evictions(nodes: list[NodeStat], budget: int, now: float, policy: str = "utility",
                     w: Optional[Weights] = None, metadata_bytes: int = 0) -> EvictionResult:
    """Choose nodes to evict until active bytes <= budget.

    policy: utility | decay | fifo | lru
    """
    w = w or Weights()
    n = len(nodes)
    cost = np.array([x.bytes + metadata_bytes for x in nodes], dtype=np.float64)
    total = int(cost.sum())
    if total <= budget or n == 0:
        return EvictionResult([], {}, total, total, True)
    alive = np.ones(n, dtype=bool)
    evictable = np.array([not (x.pinned or x.protected) for x in nodes])
    index = {x.id: i for i, x in enumerate(nodes)}
    deps = np.array([x.dependents for x in nodes], dtype=np.int64)
    # child -> parents map for dependent updates
    parents_idx = [[index[p] for p in x.parents if p in index] for x in nodes]

    have_vec = all(x.vector is not None for x in nodes)
    if policy == "utility" and have_vec:
        V = np.stack([x.vector for x in nodes]).astype(np.float32)
        red = _nn_sim(V, alive, list(range(n)))
    else:
        V = None
        red = np.zeros(n, dtype=np.float32)

    def score(i: int) -> float:
        x = nodes[i]
        if policy == "utility":
            u = utility(x, now, w, float(red[i]), int(deps[i]))
            return (u + w.w_n) / max(1.0, cost[i])
        if policy == "decay":
            last = x.accessed if x.accessed is not None else x.created
            return recency(now - last, w.tau_days)
        if policy == "fifo":
            return x.created
        if policy == "lru":
            return x.accessed if x.accessed is not None else x.created
        raise ValueError(f"unknown policy {policy}")

    scores = np.array([score(i) for i in range(n)], dtype=np.float64)
    utils = {}
    evicted: list[str] = []
    cur = total
    while cur > budget:
        cand = np.where(alive & evictable)[0]
        if cand.size == 0:
            return EvictionResult(evicted, utils, total, cur, False)
        # deterministic tie-break by index
        i = int(cand[np.lexsort((cand, scores[cand]))[0]])
        alive[i] = False
        evicted.append(nodes[i].id)
        utils[nodes[i].id] = float(scores[i])
        cur -= int(cost[i])
        if policy == "utility":
            touched = set()
            for p in parents_idx[i]:
                if alive[p]:
                    deps[p] = max(0, deps[p] - 1)
                    touched.add(p)
            if V is not None:
                # nodes whose nearest neighbour may have been i
                sims = V[alive] @ V[i]
                ai = np.flatnonzero(alive)
                hit = ai[np.abs(sims - red[ai]) < 1e-6]
                if hit.size:
                    red[hit] = _nn_sim(V, alive, list(hit))
                    touched.update(int(h) for h in hit)
            for t in touched:
                scores[t] = score(t)
    return EvictionResult(evicted, utils, total, cur, True)
