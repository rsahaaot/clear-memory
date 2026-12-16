"""Retriever: cosine search over active vectors, hard eligibility filter, rerank.

S(q,i) = w_cos * (cos+1)/2 + w_rec * r_i + w_imp * s_i      (SRS section 5)

The in-memory matrix is only a cache.  Every candidate is re-checked against
the SQL authority (state ACTIVE, same user, retrievable kind) before ranking,
so a stale cache can never surface a revoked node.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .embed import from_blob
from .policy import recency
from .store import Store


def est_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Hit:
    id: str
    kind: str
    text: str
    cos: float
    score: float
    scope: Optional[str]
    created: float


class VectorCache:
    """Per-user dense matrix of node vectors; rebuilt when the generation changes."""

    def __init__(self, store: Store, dim: int):
        self.store = store
        self.dim = dim
        self._lock = threading.Lock()
        self._gen: dict[str, int] = {}
        self._built: dict[str, tuple[int, list[str], np.ndarray]] = {}

    def bump(self, uid: str) -> None:
        with self._lock:
            self._gen[uid] = self._gen.get(uid, 0) + 1

    def get(self, uid: str, kinds: Sequence[str], states: Sequence[str] = ("ACTIVE",)) -> tuple[list[str], np.ndarray]:
        key = uid + "|" + ",".join(kinds) + "|" + ",".join(states)
        with self._lock:
            g = self._gen.get(uid, 0)
            b = self._built.get(key)
            if b is not None and b[0] == g:
                return b[1], b[2]
        q = ("SELECT id, vector FROM nodes WHERE uid=? AND vector IS NOT NULL AND kind IN (%s) "
             "AND state IN (%s)" % (",".join("?" * len(kinds)), ",".join("?" * len(states))))
        rows = self.store.read(q, [uid, *kinds, *states])
        ids = [r["id"] for r in rows]
        M = (np.stack([from_blob(r["vector"], self.dim) for r in rows]).astype(np.float32)
             if rows else np.zeros((0, self.dim), dtype=np.float32))
        with self._lock:
            self._built[key] = (g, ids, M)
        return ids, M


class Retriever:
    def __init__(self, store: Store, cache: VectorCache, settings):
        self.store = store
        self.cache = cache
        self.s = settings

    def candidates(self, uid: str, qv: np.ndarray, pool: int, kinds: Sequence[str],
                   states: Sequence[str] = ("ACTIVE",)) -> list[tuple[str, float]]:
        ids, M = self.cache.get(uid, kinds, states)
        if not ids:
            return []
        sims = M @ qv.astype(np.float32)
        k = min(pool, len(ids))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(ids[i], float(sims[i])) for i in top]

    def search(self, uid: str, qv: np.ndarray, top_k: Optional[int] = None, now: Optional[float] = None,
               kinds: Optional[Sequence[str]] = None, token_limit: Optional[int] = None,
               rerank: bool = True, verify: bool = True, include_superseded: bool = False) -> list[Hit]:
        s = self.s
        top_k = s.top_k if top_k is None else top_k
        token_limit = s.evidence_token_limit if token_limit is None else token_limit
        kinds = tuple(kinds or s.retrievable_kinds)
        now = time.time() if now is None else now
        states = ("ACTIVE", "SUPERSEDED") if include_superseded else ("ACTIVE",)
        cands = self.candidates(uid, qv, s.pool, kinds, states)
        if not cands:
            return []
        ids = [c[0] for c in cands]
        cos = dict(cands)
        # Hard authorisation / eligibility filter against the SQL authority.
        # Authoritative recheck: node state, kind and payload, and for derived nodes the
        # served expression must be alive (content-level eligibility).
        q = ("SELECT n.id, n.kind, n.state, n.payload, n.created, n.accessed, n.importance, n.scope, "
             "n.expr_group, e.dead AS edead, e.text IS NOT NULL AS etext FROM nodes n "
             "LEFT JOIN expressions e ON e.uid=n.uid AND e.node_id=n.id AND e.group_id=n.expr_group "
             "WHERE n.uid=? AND n.id IN (%s)" % ",".join("?" * len(ids)))
        rows = {r["id"]: r for r in self.store.read(q, [uid, *ids])}
        hits: list[Hit] = []
        for nid in ids:
            r = rows.get(nid)
            if r is None:
                continue
            if verify and (r["state"] not in states or r["kind"] not in kinds or r["payload"] is None):
                continue
            if verify and getattr(s, "expr_guard", True) and r["expr_group"] is not None and r["state"] == "ACTIVE" and \
                    (r["edead"] is None or int(r["edead"]) == 1 or not r["etext"]):
                continue
            c = cos[nid]
            if rerank:
                last = r["accessed"] if r["accessed"] is not None else r["created"]
                sc = (s.w_cos * (c + 1.0) / 2.0 + s.w_rec * recency(now - last, s.tau_days)
                      + s.w_imp * float(r["importance"]))
            else:
                sc = c
            hits.append(Hit(nid, r["kind"], r["payload"] or "", c, sc, r["scope"], r["created"]))
        hits.sort(key=lambda h: (-h.score, h.id))
        out, used = [], 0
        for h in hits:
            t = est_tokens(h.text)
            if used + t > token_limit:
                continue
            out.append(h)
            used += t
            if len(out) >= top_k:
                break
        return out

    def vector_only(self, uid: str, qv: np.ndarray, top_k: int, kinds: Sequence[str]) -> list[tuple[str, float]]:
        """Baseline: plain cosine top-k over the vector cache, no SQL recheck, no rerank."""
        return self.candidates(uid, qv, top_k, kinds)
