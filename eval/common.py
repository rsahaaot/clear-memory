"""Shared evaluation utilities: embedding cache, memory construction from LoCoMo,
provenance-origin tracing, gold labels and answer scoring."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import string
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.controller import ClearMemory  # noqa: E402
from app.embed import Embedder  # noqa: E402
from eval.adapters import Conversation, load_locomo  # noqa: E402

DATA = Path(os.environ.get("CLEAR_DATA", ROOT / "data"))
RUNS = ROOT / "runs"
LOCOMO_PATH = DATA / "locomo10.json"
LME_S_PATH = DATA / "longmemeval_s_cleaned.json"
SEEDS = [11, 22, 33, 44, 55]
DEV_CONVS = ["conv-26", "conv-30"]          # tuning only; never reported as test


# ------------------------------------------------------------------ embeddings
class EmbCache:
    def __init__(self, path: Path, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.path = Path(path)
        self.emb = Embedder(model)
        self.keys: dict[str, int] = {}
        self.M = np.zeros((0, 384), dtype=np.float32)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.M = z["M"]
            self.keys = {k: i for i, k in enumerate(z["keys"].tolist())}

    @staticmethod
    def h(t: str) -> str:
        return hashlib.sha1(t.encode("utf-8")).hexdigest()

    def ensure(self, texts: Iterable[str], batch: int = 256) -> None:
        todo = list(dict.fromkeys(t for t in texts if self.h(t) not in self.keys))
        for i in range(0, len(todo), 4096):
            chunk = todo[i:i + 4096]
            V = self.emb.encode(chunk)
            base = self.M.shape[0]
            self.M = np.vstack([self.M, V]).astype(np.float32)
            for j, t in enumerate(chunk):
                self.keys[self.h(t)] = base + j
            self.save()                      # checkpoint after every chunk

    def save(self) -> None:
        keys = np.array(sorted(self.keys, key=self.keys.get))
        np.savez(self.path, M=self.M, keys=keys)

    def get(self, t: str) -> np.ndarray:
        return self.M[self.keys[self.h(t)]]


# ------------------------------------------------------------------ settings
def eval_settings(db_path: str, **kw):
    base = dict(db_path=db_path, llm_backend="none", hmac_key="eval-key", track_access=False,
                cache_enabled=False)
    base.update(kw)
    return load_settings(str(ROOT / "configs" / "base.json"), **base)


VARIANTS = {
    "B0": {},                                                     # no forgetting applied
    "B3": dict(provenance=False, replay_registry=False, rebuild_summaries=False),
    "B4": dict(alt_support=False, rebuild_summaries=False),
    "A2": dict(alt_support=False, rebuild_summaries=True),
    "P": dict(),
    # deferred content handling: state-level closure only, content repaired by cleanup
    "D": dict(atomic_content=False, expr_propagation=False, expr_guard=False),
}


# ------------------------------------------------------------------ build
def build_conversation(conv: Conversation, db_path: str, emb: EmbCache, alias: float = 0.90,
                       digests: bool = False, prov_map: Optional[dict] = None,
                       **variant) -> tuple[ClearMemory, dict]:
    """Ingest a LoCoMo conversation.

    sources  : every dialogue turn (id = dia_id)
    facts    : every LoCoMo observation; support = AND(evidence turns).  With ``prov_map``
               the evidence comes from an automatic attribution instead of the gold links;
               an observation with no attributed turn hangs off an "unattributed" root that
               is never revoked.  Near-duplicates of the same speaker (cosine >= alias)
               become alternative (OR) support groups of one fact node.
    summaries: every LoCoMo session summary, support = AND(all turns of the session)
    digests  : (optional) a level-1 digest per session built from that session's facts
               (each fact pinned to the wording it served) and a level-2 digest per block
               of four sessions built from level-1 digests
    """
    for suf in ("", "-wal", "-shm", ".journal", ".key"):
        p = Path(db_path + suf)
        if p.exists():
            p.unlink()
    s = eval_settings(db_path, alias_threshold=alias, **variant)
    m = ClearMemory(s)
    uid = conv.sample_id
    for seq, t in enumerate(conv.turns):
        m.add_event(uid, t.dia_id, seq, t.text, speaker=t.speaker, scope=f"S{t.session}", created=t.time,
                    source_id=t.dia_id, vector=emb.get(t.body()))
    orphan = None
    obs_node = {}
    for o in sorted(conv.observations, key=lambda o: (o.session, o.key)):
        ev = list(o.evidence) if prov_map is None else list(prov_map.get(f"{uid}|{o.key}", []))
        if not ev:
            if orphan is None:
                orphan = m.add_event(uid, "UNATTRIBUTED", len(conv.turns) + 1, "(unattributed facts)",
                                     source_id="UNATTRIBUTED", created=conv.turns[0].time,
                                     vector=emb.get(conv.turns[0].body()))["source_id"]
            ev = [orphan]
        created = max([t.time for t in conv.turns if t.dia_id in ev] or [conv.turns[0].time])
        nid = m.add_derived(uid, "fact", o.text, [ev], scope=f"S{o.session}", created=created,
                            subject=o.speaker, node_id=o.key, vector=emb.get(o.text))
        obs_node[o.key] = nid
    by_s = conv.turns_by_session()
    for s_, txt in conv.summaries.items():
        m.add_derived(uid, "summary", txt, [[t.dia_id for t in by_s[s_]]], scope=f"S{s_}",
                      created=max(t.time for t in by_s[s_]), node_id=f"SUM{s_}", vector=emb.get(txt))
    if digests:
        lvl1 = {}
        for s_ in sorted(by_s):
            fids = list(dict.fromkeys(obs_node[o.key] for o in conv.observations if o.session == s_))
            if not fids:
                continue
            texts = [m.store.node(uid, f)["payload"] for f in fids]
            txt = " ".join(t.rstrip(".") + "." for t in texts)
            emb.ensure([txt])
            lvl1[s_] = m.add_derived(uid, "summary", txt, [fids], scope=f"D{s_}", node_id=f"DIG{s_}",
                                     created=max(t.time for t in by_s[s_]), vector=emb.get(txt))
        keys = sorted(lvl1)
        for b in range(0, len(keys), 4):
            ids = [lvl1[k] for k in keys[b:b + 4]]
            txt = " ".join(m.store.node(uid, i)["payload"] for i in ids)
            emb.ensure([txt])
            m.add_derived(uid, "summary", txt, [ids], scope=f"L2_{b // 4}", node_id=f"DIG2_{b // 4}",
                          created=max(t.time for t in by_s[keys[min(b + 3, len(keys) - 1)]]), vector=emb.get(txt))
    m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
    return m, obs_node


def clone_db(src: str, dst: str) -> None:
    for suf in ("", ".key"):
        if Path(src + suf).exists():
            shutil.copyfile(src + suf, dst + suf)
    for suf in ("-wal", "-shm", ".journal"):
        p = Path(dst + suf)
        if p.exists():
            p.unlink()


# ------------------------------------------------------------------ origins
class OriginIndex:
    """Maps current node content back to the LoCoMo dialogue turns it came from."""

    def __init__(self, conv: Conversation):
        self.turn_ids = {t.dia_id for t in conv.turns}
        self.obs_by_text: dict[str, list] = {}
        for o in conv.observations:
            self.obs_by_text.setdefault(o.text, []).append(set(o.evidence))
        by_s = conv.turns_by_session()
        self.summary_origin = {f"SUM{s}": {t.dia_id for t in by_s[s]} for s in conv.summaries}

    def fact_origins(self, text: str) -> list:
        """Alternative origin sets of a fact text (identical texts from several observations)."""
        return self.obs_by_text.get(text, [set()])

    def item(self, m: ClearMemory, uid: str, nid: str, kind: str, text: str) -> list:
        """Constituents of a retrieved item; each constituent is a list of alternative origin sets.
        Judged from the item's *content*, independently of the provenance the system recorded:
        a summary or digest is traced through every observation text it contains."""
        if kind == "source":
            return [[{nid}]]
        if kind == "fact":
            return [self.fact_origins(text)]
        if nid in self.summary_origin:
            return [[self.summary_origin[nid]]]
        out = [self.obs_by_text[o] for o in self._contained(text)]
        return out or [[set()]]

    def _contained(self, text: str) -> list:
        t = text or ""
        return [o for o in self.obs_by_text if o.rstrip(".") in t]


def leaks(constituents: list, F: set) -> bool:
    """True if some constituent can only have come from revoked turns."""
    return any(all(bool(o & F) for o in alts) for alts in constituents)


def covered(constituents: list) -> set:
    out = set()
    for alts in constituents:
        for o in alts:
            out |= o
    return out


# ------------------------------------------------------------------ answer scoring
_ARTICLES = re.compile(r"\b(a|an|the|and)\b")


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def contains_gold(pred: str, gold: str) -> bool:
    g = normalize_answer(gold)
    return bool(g) and g in normalize_answer(pred)


# ------------------------------------------------------------------ manifest
def manifest(extra: dict) -> dict:
    def _git():
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    import sentence_transformers
    return {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0],
            "platform": platform.platform(), "numpy": np.__version__,
            "sentence_transformers": sentence_transformers.__version__, "git": _git(), **extra}


def bootstrap_ci(values_by_cluster: dict, stat=np.mean, n: int = 10000, seed: int = 0) -> tuple:
    """Cluster bootstrap: resample clusters (e.g. conversations or events) with replacement."""
    rng = np.random.default_rng(seed)
    keys = list(values_by_cluster)
    arrs = [np.asarray(values_by_cluster[k], dtype=float) for k in keys]
    point = float(stat(np.concatenate(arrs))) if arrs else float("nan")
    boots = []
    for _ in range(n):
        idx = rng.integers(0, len(keys), len(keys))
        boots.append(stat(np.concatenate([arrs[i] for i in idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
