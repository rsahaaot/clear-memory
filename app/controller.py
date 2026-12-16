"""CLEAR memory controller.

The controller, not the LLM, is the authority for consent, version
eligibility and deletion.  It ties together the SQL store, the provenance
graph, the retriever, the epoch fence, the cleanup worker and the budget
policy.  Every public method is scoped by the authenticated uid.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import provenance as prov
from .config import Settings
from .embed import Embedder, from_blob, to_blob
from .extract import ClaimExtractor, canonical_key
from .llm import ABSTAIN, Evidence, LLMUnavailable, OllamaGateway, build_messages
from .policy import NodeStat, Weights, select_evictions
from .retrieve import Hit, Retriever, VectorCache
from .store import DENIED_STATES, Store, now as _now


# ---------------------------------------------------------------- errors
class ClearError(Exception):
    status = 400


class Conflict(ClearError):
    status = 409


class NotFound(ClearError):
    status = 404


class Ambiguous(ClearError):
    status = 409


class Unavailable(ClearError):
    status = 503


class Invalid(ClearError):
    status = 422


@dataclass
class QueryResult:
    answer: Optional[str]
    evidence_ids: list
    epoch: int
    hits: list = field(default_factory=list)
    retries: int = 0
    cached: bool = False


FORGET_SOURCE = "FORGET_SOURCE"
FORGET_CLAIM = "FORGET_CLAIM"


class ClearMemory:
    def __init__(self, settings: Settings, embedder: Optional[Embedder] = None,
                 llm: Optional[OllamaGateway] = None, recover: bool = True):
        self.s = settings
        self.store = Store(settings.db_path)
        self.embedder = embedder or Embedder(settings.embed_model, settings.embed_dim)
        if llm is None and settings.llm_backend == "ollama":
            llm = OllamaGateway(settings.ollama_url, settings.llm_model, settings.llm_timeout,
                                settings.llm_num_predict, settings.llm_seed)
        self.llm = llm
        self.extractor = ClaimExtractor(llm) if llm is not None else None
        self.cache = VectorCache(self.store, settings.embed_dim)
        self.retriever = Retriever(self.store, self.cache, settings)
        self._ulocks: dict[str, threading.RLock] = {}
        self._ulocks_guard = threading.Lock()
        self._key = self._load_key()
        # test hooks
        self.after_generate: Optional[Callable[[str], None]] = None
        self.last_publish: float = 0.0
        self.last_commit: float = 0.0
        if recover:
            self.recover()

    # ------------------------------------------------------------ plumbing
    def _load_key(self) -> bytes:
        if self.s.hmac_key:
            return self.s.hmac_key.encode()
        if self.s.db_path == ":memory:":
            return secrets.token_bytes(32)
        kp = Path(self.s.db_path + ".key")
        if not kp.exists():
            kp.write_text(secrets.token_hex(32), encoding="utf-8")
            try:
                os.chmod(kp, 0o600)
            except OSError:
                pass
        return kp.read_text(encoding="utf-8").strip().encode()

    def ulock(self, uid: str) -> threading.RLock:
        with self._ulocks_guard:
            lk = self._ulocks.get(uid)
            if lk is None:
                lk = self._ulocks[uid] = threading.RLock()
            return lk

    def token(self, *parts: str) -> str:
        return hmac.new(self._key, "\x1f".join(parts).encode(), hashlib.sha256).hexdigest()

    def epoch(self, uid: str) -> int:
        return self.store.epoch(uid)

    def close(self) -> None:
        self.store.close()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    # ------------------------------------------------------------ journal
    def _journal(self, rec: dict) -> None:
        if self.s.db_path == ":memory:" or not self.s.journal_enabled:
            return
        jp = self.s.resolved_journal()
        line = json.dumps(rec, sort_keys=True)
        with open(jp, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def recover(self) -> dict:
        """Replay the revocation journal before serving (restore quarantine).

        A database restored from an older backup may contain nodes that were
        revoked after the backup was taken.  The append-only journal holds
        only opaque ids; every journalled target is forced back to a denied
        state and its closure re-propagated.
        """
        jp = self.s.resolved_journal()
        if self.s.db_path == ":memory:" or not self.s.journal_enabled or not Path(jp).exists():
            return {"replayed": 0}
        replayed = 0
        for line in Path(jp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uid, targets, op_id = rec["uid"], rec["targets"], rec["op_id"]
            states = self.store.states(uid, targets)
            pending = [t for t in targets if states.get(t) not in DENIED_STATES and t in states]
            event_ids = rec.get("event_ids", [])
            with self.ulock(uid), self.store.tx() as conn:
                self.store.ensure_user(conn, uid)
                if pending:
                    self.store.bump_epoch(conn, uid)
                    prov.closure(conn, uid, pending, alt_support=rec.get("alt", True),
                                 provenance=rec.get("prov", True), atomic=self.s.atomic_content,
                                 expr_propagation=self.s.expr_propagation)
                    # a restored database may hold answers cached before the forget
                    conn.execute("DELETE FROM cache WHERE uid=?", (uid,))
                    replayed += 1
                # a backup taken before the event arrived has no registry row: recreate it as revoked
                seqs = rec.get("event_seqs", {})
                for ev in event_ids:
                    if ev in seqs:
                        conn.execute("INSERT OR IGNORE INTO events(uid, event_id, seq, status, received) "
                                     "VALUES (?,?,?,?,?)", (uid, ev, int(seqs[ev]), "REVOKED", _now()))
                    conn.execute("UPDATE events SET status='REVOKED' WHERE uid=? AND event_id=?", (uid, ev))
                if rec.get("max_seq") is not None:
                    conn.execute("UPDATE users SET max_seq=MAX(max_seq, ?) WHERE uid=?", (int(rec["max_seq"]), uid))
                op = conn.execute("SELECT 1 FROM operations WHERE uid=? AND op_id=?", (uid, op_id)).fetchone()
                if op is None:
                    conn.execute("INSERT INTO operations(uid, op_id, op_type, epoch, logical_status, "
                                 "purge_status, n_targets, n_closure, created, committed, detail) "
                                 "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                 (uid, op_id, rec.get("op_type", FORGET_SOURCE), self.store.epoch(uid),
                                  "LOGICALLY_REVOKED", "PENDING", len(targets), 0, _now(), _now(),
                                  "replayed from journal"))
                # make sure cleanup jobs exist for everything denied
                for r in conn.execute("SELECT id FROM nodes WHERE uid=? AND state IN ('REVOKED','INVALID') "
                                      "AND (payload IS NOT NULL OR vector IS NOT NULL)", (uid,)):
                    conn.execute("INSERT OR IGNORE INTO jobs(uid, op_id, node_id, status) VALUES (?,?,?,?)",
                                 (uid, op_id, r[0], "PENDING"))
                    conn.execute("UPDATE operations SET purge_status='PENDING' WHERE uid=? AND op_id=?",
                                 (uid, op_id))
            self.cache.bump(uid)
            if pending:
                self.cleanup(uid, op_id)
        return {"replayed": replayed}

    # ------------------------------------------------------------ ingest
    def add_event(self, uid: str, event_id: Optional[str], seq: Optional[int], text: str, *,
                  speaker: str = "", scope: Optional[str] = None, created: Optional[float] = None,
                  claims: Optional[list[dict]] = None, extract: bool = False,
                  importance: float = 0.5, source_id: Optional[str] = None,
                  reauthorize: bool = False, vector: Optional[np.ndarray] = None) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise Invalid("text must be non-empty")
        created = _now() if created is None else float(created)
        body = f"{speaker}: {text}" if speaker else text
        vec = vector if vector is not None else self.embed([body])[0]
        extracted = []
        if extract:
            if self.extractor is None:
                raise Unavailable("claim extractor (LLM) not configured")
            try:
                extracted = [
                    {"text": c.text(), "key": c.key, "value": c.value, "evidence": c.evidence,
                     "review": c.review, "subject": c.subject}
                    for c in self.extractor.extract(text, speaker=speaker, scope="")]
            except LLMUnavailable as e:
                raise Unavailable(f"extractor unavailable: {e}") from e
        all_claims = list(claims or []) + extracted
        claim_vecs = self.embed([c["text"] for c in all_claims]) if all_claims else None

        with self.ulock(uid), self.store.tx() as conn:
            self.store.ensure_user(conn, uid)
            u = conn.execute("SELECT epoch, max_seq FROM users WHERE uid=?", (uid,)).fetchone()
            max_seq = int(u["max_seq"])
            if event_id is None:
                event_id = str(uuid.uuid4())
            if seq is None:
                seq = max_seq + 1
            ev = conn.execute("SELECT seq, status FROM events WHERE uid=? AND event_id=?",
                              (uid, event_id)).fetchone()
            if ev is not None:
                if ev["status"] == "REVOKED":
                    raise Conflict("event was revoked; replay rejected")
                if int(ev["seq"]) != int(seq):
                    raise Conflict("event id reused with a different sequence number")
                src = conn.execute("SELECT id FROM nodes WHERE uid=? AND event_id=? AND kind='source'",
                                   (uid, event_id)).fetchone()
                facts = [r[0] for r in conn.execute(
                    "SELECT DISTINCT s.child FROM supports s JOIN nodes n ON n.uid=s.uid AND n.id=s.child "
                    "WHERE s.uid=? AND s.parent=? AND n.kind='fact'", (uid, src[0] if src else ""))]
                return {"event_id": event_id, "source_id": src[0] if src else None, "claim_ids": facts,
                        "epoch": int(u["epoch"]), "status": "DUPLICATE"}
            if self.s.replay_registry and int(seq) <= max_seq:
                raise Conflict(f"stale sequence {seq} <= {max_seq}")
            if self.s.replay_registry:
                conn.execute("INSERT INTO events(uid, event_id, seq, status, received) VALUES (?,?,?,?,?)",
                             (uid, event_id, int(seq), "ACTIVE", _now()))
                conn.execute("UPDATE users SET max_seq=? WHERE uid=?", (int(seq), uid))
            else:   # naive baseline: no sequencing, the event row is just a lookup entry
                conn.execute("INSERT OR REPLACE INTO events(uid, event_id, seq, status, received) "
                             "SELECT ?, ?, COALESCE(MAX(seq), 0) + 1, 'ACTIVE', ? FROM events WHERE uid=?",
                             (uid, event_id, _now(), uid))
            sid = source_id or str(uuid.uuid4())
            self._insert_node(conn, uid, sid, "source", body, vec, created, importance=importance,
                              event_seq=int(seq), event_id=event_id, scope=scope, topo=0)
            claim_ids, blocked = [], 0
            for k, c in enumerate(all_claims):
                key = c.get("key") or None
                if key and self.s.reconsent_policy == "block_claim_key" and not reauthorize:
                    tok = self.token(uid, "claim", key)
                    if conn.execute("SELECT 1 FROM revocations WHERE uid=? AND scope_token=?",
                                    (uid, tok)).fetchone():
                        blocked += 1
                        continue
                cid = self._add_fact(conn, uid, c["text"], [[sid]], claim_vecs[k], created,
                                     claim_key=key, value=c.get("value"), scope=scope,
                                     importance=float(c.get("importance", importance)),
                                     subject=c.get("subject"), node_id=c.get("id"))
                claim_ids.append(cid)
            epoch = int(conn.execute("SELECT epoch FROM users WHERE uid=?", (uid,)).fetchone()[0])
        self.cache.bump(uid)
        self._maybe_compact(uid)
        return {"event_id": event_id, "source_id": sid, "claim_ids": claim_ids, "epoch": epoch,
                "status": "ACCEPTED", "blocked_claims": blocked}

    def _insert_node(self, conn, uid, nid, kind, payload, vec, created, *, claim_key=None, version=1,
                     importance=0.5, pinned=False, event_seq=None, event_id=None, scope=None, topo=0,
                     state="ACTIVE", subject=None, expr_group=None):
        blob = to_blob(vec, self.s.embed_dim) if vec is not None else None
        nbytes = len(payload.encode("utf-8")) + (len(blob) if blob else 0)
        try:
            conn.execute(
                "INSERT INTO nodes(uid, id, claim_key, version, kind, state, payload, vector, nbytes, "
                "created, accessed, hits, importance, pinned, event_seq, event_id, scope, subject, topo, expr_group) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,NULL,0,?,?,?,?,?,?,?,?)",
                (uid, nid, claim_key, version, kind, state, payload, blob, nbytes, created,
                 float(importance), int(bool(pinned)), event_seq, event_id, scope, subject, topo, expr_group))
        except Exception as e:
            if "UNIQUE" in str(e):
                raise Conflict(f"node id already exists") from e
            raise

    def _add_fact(self, conn, uid, text, groups, vec, created, *, claim_key=None, value=None,
                  scope=None, importance=0.5, subject=None, node_id=None, kind="fact") -> str:
        topo = prov.validate_groups(conn, uid, groups)
        version, old = 1, None
        # 1. claim-key versioning: same key + same value -> duplicate expression of the
        #    current version; same key + different value -> new version supersedes old.
        if claim_key and kind == "fact":
            cur = conn.execute("SELECT id, version, topo FROM nodes WHERE uid=? AND claim_key=? "
                               "AND state='ACTIVE' AND kind='fact' ORDER BY version DESC LIMIT 1",
                               (uid, claim_key)).fetchone()
            r = conn.execute("SELECT COALESCE(MAX(version),0) FROM nodes WHERE uid=? AND claim_key=?",
                             (uid, claim_key)).fetchone()
            version = int(r[0]) + 1
            if cur is not None:
                cur_val = conn.execute("SELECT text FROM expressions WHERE uid=? AND node_id=? "
                                       "AND text IS NOT NULL ORDER BY group_id LIMIT 1",
                                       (uid, cur["id"])).fetchone()
                same = value is not None and cur_val is not None and \
                    _val_of(cur_val[0]) == (value or "").strip().lower()
                if same and int(cur["topo"]) >= topo:
                    return self._add_alias(conn, uid, cur["id"], text, groups, vec, value)
                old = cur["id"]
        # 2. alias merge by embedding similarity (duplicate expressions of an unkeyed fact)
        if kind == "fact" and not claim_key and self.s.alias_threshold > 0 and vec is not None:
            target = self._alias_candidate(conn, uid, vec, subject, topo)
            if target is not None:
                return self._add_alias(conn, uid, target, text, groups, vec, value)
        nid = node_id or str(uuid.uuid4())
        self._insert_node(conn, uid, nid, kind, text, vec, created, claim_key=claim_key, version=version,
                          importance=importance, scope=scope, topo=topo, subject=subject, expr_group=0)
        prov.add_support(conn, uid, nid, groups)
        blob = to_blob(vec, self.s.embed_dim) if vec is not None else None
        stored = f"{text}\x1e{value}" if value is not None else text
        conn.executemany("INSERT INTO expressions(uid, node_id, group_id, text, vector) VALUES (?,?,?,?,?)",
                         [(uid, nid, g, stored, blob) for g in range(len(groups))])
        if old is not None:
            self._supersede(conn, uid, old)
        return nid

    def _alias_candidate(self, conn, uid, vec, subject, topo) -> Optional[str]:
        rows = conn.execute("SELECT id, vector, topo, subject FROM nodes WHERE uid=? AND kind='fact' "
                            "AND state='ACTIVE' AND claim_key IS NULL AND vector IS NOT NULL", (uid,)).fetchall()
        best, best_s = None, -1.0
        for r in rows:
            if int(r["topo"]) < topo:
                continue          # alias node must sit above every new parent
            if subject is not None and r["subject"] not in (None, subject):
                continue
            s = float(from_blob(r["vector"], self.s.embed_dim) @ vec)
            if s > best_s:
                best, best_s = r["id"], s
        return best if best is not None and best_s >= self.s.alias_threshold else None

    def _add_alias(self, conn, uid, nid, text, groups, vec, value) -> str:
        start = prov.next_group_id(conn, uid, nid)
        gids = prov.add_support(conn, uid, nid, groups, start_group=start)
        blob = to_blob(vec, self.s.embed_dim) if vec is not None else None
        stored = f"{text}\x1e{value}" if value is not None else text
        for g in gids:
            conn.execute("INSERT INTO expressions(uid, node_id, group_id, text, vector) VALUES (?,?,?,?,?)",
                         (uid, nid, g, stored, blob))
        return nid

    def _supersede(self, conn, uid, old_id: str) -> list[str]:
        changed = prov.closure(conn, uid, [old_id], target_state="SUPERSEDED", descend_state="SUPERSEDED",
                               alt_support=self.s.alt_support, provenance=self.s.provenance,
                               affected_states=("ACTIVE",), atomic=self.s.atomic_content,
                               expr_propagation=self.s.expr_propagation, deny_content=False).changed
        # stale summaries built on the old value are rebuilt from current evidence
        for nid in changed[1:]:
            r = conn.execute("SELECT kind FROM nodes WHERE uid=? AND id=?", (uid, nid)).fetchone()
            if r and r[0] == "summary" and self.s.rebuild_summaries:
                self._rebuild_summary(conn, uid, nid)
        self.store.bump_epoch(conn, uid)
        return changed

    def add_derived(self, uid: str, kind: str, text: str, groups: Sequence[Sequence[str]], *,
                    claim_key: Optional[str] = None, value: Optional[str] = None,
                    scope: Optional[str] = None, created: Optional[float] = None,
                    importance: float = 0.5, subject: Optional[str] = None,
                    node_id: Optional[str] = None, vector: Optional[np.ndarray] = None) -> str:
        """Add a derived fact or summary with explicit AND/OR support sets."""
        if kind not in ("fact", "summary"):
            raise Invalid("derived kind must be fact or summary")
        vec = vector if vector is not None else self.embed([text])[0]
        created = _now() if created is None else float(created)
        with self.ulock(uid), self.store.tx() as conn:
            self.store.ensure_user(conn, uid)
            try:
                nid = self._add_fact(conn, uid, text, [list(g) for g in groups], vec, created,
                                     claim_key=claim_key, value=value, scope=scope, importance=importance,
                                     subject=subject, node_id=node_id, kind=kind)
            except prov.ProvenanceError as e:
                raise Invalid(str(e)) from e
        self.cache.bump(uid)
        return nid

    def build_summary(self, uid: str, scope: str, use_llm: bool = False,
                      created: Optional[float] = None) -> Optional[str]:
        """Create a summary of the active facts in `scope` (AND-support on those facts)."""
        rows = self.store.read("SELECT id, payload FROM nodes WHERE uid=? AND kind='fact' AND state='ACTIVE' "
                               "AND scope=? ORDER BY created, id", (uid, scope))
        if not rows:
            return None
        text = self._summarise([r["payload"] for r in rows], use_llm)
        return self.add_derived(uid, "summary", text, [[r["id"] for r in rows]], scope=scope, created=created)

    def _summarise(self, texts: list[str], use_llm: bool) -> str:
        if use_llm and self.llm is not None:
            msgs = [{"role": "system", "content": "Summarise the user facts below in 2-3 sentences. "
                     "Use only these facts; do not add anything."},
                    {"role": "user", "content": "\n".join(f"- {t}" for t in texts)}]
            try:
                return self.llm.generate(msgs).strip()
            except LLMUnavailable:
                pass
        return " ".join(t.rstrip(".") + "." for t in texts)

    def _successor(self, conn, uid: str, nid: str) -> Optional[str]:
        seen = set()
        while nid and nid not in seen:
            seen.add(nid)
            r = conn.execute("SELECT state, replaced_by FROM nodes WHERE uid=? AND id=?", (uid, nid)).fetchone()
            if r is None:
                return None
            if r["state"] == "ACTIVE":
                return nid
            nid = r["replaced_by"]
        return None

    def _rebuild_summary(self, conn, uid: str, old_id: str) -> Optional[str]:
        """Rebuild an invalidated summary from evidence that is still eligible: surviving derived
        parents (or the successors of rebuilt parents) and, for summaries written directly from
        turns, the still-active facts of the same scope."""
        old = conn.execute("SELECT scope, version, created FROM nodes WHERE uid=? AND id=?", (uid, old_id)).fetchone()
        if old is None:
            return None
        parents = [r[0] for r in conn.execute("SELECT DISTINCT p.id FROM supports s JOIN nodes p ON p.uid=s.uid "
                                              "AND p.id=s.parent WHERE s.uid=? AND s.child=? AND p.kind!='source' "
                                              "ORDER BY p.created, p.id", (uid, old_id))]
        has_source_parent = conn.execute("SELECT 1 FROM supports s JOIN nodes p ON p.uid=s.uid AND p.id=s.parent "
                                         "WHERE s.uid=? AND s.child=? AND p.kind='source' LIMIT 1", (uid, old_id)).fetchone()
        ids = []
        for p in parents:
            q = self._successor(conn, uid, p)
            if q and q not in ids:
                ids.append(q)
        if has_source_parent and old["scope"] is not None:
            for r in conn.execute("SELECT id FROM nodes WHERE uid=? AND kind='fact' AND state='ACTIVE' AND scope=? "
                                  "AND payload IS NOT NULL ORDER BY created, id", (uid, old["scope"])):
                if r[0] not in ids:
                    ids.append(r[0])
        ids = [i for i in ids if prov.expression_alive(conn, uid, i, conn.execute(
            "SELECT expr_group FROM nodes WHERE uid=? AND id=?", (uid, i)).fetchone()[0])]
        extractive = False
        if not ids and has_source_parent:
            # a digest written directly from turns: re-extract it from the turns that survive
            ids = [r[0] for r in conn.execute(
                "SELECT DISTINCT p.id FROM supports s JOIN nodes p ON p.uid=s.uid AND p.id=s.parent "
                "WHERE s.uid=? AND s.child=? AND p.kind='source' AND p.state='ACTIVE' AND p.payload IS NOT NULL "
                "ORDER BY p.created, p.id", (uid, old_id))]
            extractive = True
        if not ids:
            return None
        texts = [conn.execute("SELECT payload FROM nodes WHERE uid=? AND id=?", (uid, i)).fetchone()[0] for i in ids]
        text = digest_text(texts) if extractive else self._summarise(texts, use_llm=False)
        vec = self.embed([text])[0]
        nid = str(uuid.uuid4())
        topo = prov.validate_groups(conn, uid, [ids])
        self._insert_node(conn, uid, nid, "summary", text, vec, float(old["created"]),
                          version=int(old["version"]) + 1, scope=old["scope"], topo=topo, expr_group=0)
        prov.add_support(conn, uid, nid, [ids])
        conn.execute("INSERT INTO expressions(uid, node_id, group_id, text, vector, dead) VALUES (?,?,?,?,?,0)",
                     (uid, nid, 0, text, to_blob(vec, self.s.embed_dim)))
        conn.execute("UPDATE nodes SET replaced_by=? WHERE uid=? AND id=?", (nid, uid, old_id))
        return nid

    # ------------------------------------------------------------ forget
    def resolve(self, uid: str, scope_type: str, selector: Any, op_hint: Optional[str] = None) -> dict:
        """Resolve a forget request to exact user-scoped ids.  No mutation."""
        st = scope_type
        targets: list[str] = []
        op = FORGET_SOURCE
        candidates: list[dict] = []
        sel = selector if isinstance(selector, list) else [selector]
        if st == "event":
            for ev in sel:
                targets += [r[0] for r in self.store.read(
                    "SELECT id FROM nodes WHERE uid=? AND event_id=? AND kind='source' "
                    "AND state NOT IN ('REVOKED','INVALID')", (uid, str(ev)))]
        elif st == "scope":
            for sc in sel:
                targets += [r[0] for r in self.store.read(
                    "SELECT id FROM nodes WHERE uid=? AND scope=? AND kind='source' "
                    "AND state NOT IN ('REVOKED','INVALID')", (uid, str(sc)))]
        elif st == "node":
            rows = self.store.states(uid, [str(x) for x in sel])
            targets = [k for k, v in rows.items() if v not in DENIED_STATES]
            kinds = {r["kind"] for r in self.store.read(
                "SELECT kind FROM nodes WHERE uid=? AND id IN (%s)" % ",".join("?" * len(targets)),
                [uid, *targets])} if targets else set()
            op = FORGET_CLAIM if kinds and kinds <= {"fact"} else FORGET_SOURCE
        elif st == "claim":
            for key in sel:
                targets += [r[0] for r in self.store.read(
                    "SELECT id FROM nodes WHERE uid=? AND claim_key=? AND state NOT IN ('REVOKED','INVALID')",
                    (uid, str(key)))]
            op = FORGET_CLAIM
        elif st == "text":
            qv = self.embed([str(sel[0])])[0]
            hits = self.retriever.search(uid, qv, top_k=10, kinds=("fact", "source"), rerank=False)
            hits = [h for h in hits if h.cos >= self.s.resolve_min_sim]
            candidates = [{"id": h.id, "kind": h.kind, "similarity": round(h.cos, 3), "preview": h.text[:160]}
                          for h in hits]
            if len(hits) == 1 or (len(hits) > 1 and hits[0].cos - hits[1].cos >= self.s.resolve_margin):
                targets = [hits[0].id]
                op = FORGET_CLAIM if hits[0].kind == "fact" else FORGET_SOURCE
            else:
                return {"scope_type": st, "targets": [], "ambiguous": True, "candidates": candidates,
                        "epoch": self.epoch(uid), "confirmation_token": None,
                        "message": "Several memories match; confirm by node id."}
        else:
            raise Invalid("scope_type must be one of event, scope, node, claim, text")
        targets = sorted(set(targets))
        if not targets:
            raise NotFound("nothing in memory matches that selector")
        if op_hint in (FORGET_SOURCE, FORGET_CLAIM):
            op = op_hint
        epoch = self.epoch(uid)
        closure = self.preview_closure(uid, targets, op)
        tok = self._make_confirm(uid, op, targets, epoch)
        return {"scope_type": st, "operation": op, "targets": targets, "ambiguous": False,
                "candidates": candidates, "epoch": epoch, "confirmation_token": tok,
                "closure_counts": closure}

    def preview_closure(self, uid: str, targets: list[str], op: str) -> dict:
        """Dry-run the invalidation inside a rolled-back transaction."""
        counts: dict[str, int] = {}

        class _Rollback(Exception):
            pass
        try:
            with self.ulock(uid), self.store.tx() as conn:
                tg = self._expand_targets(conn, uid, targets, op)
                changed = self._closure(conn, uid, tg).changed
                for nid in changed:
                    k = conn.execute("SELECT kind FROM nodes WHERE uid=? AND id=?", (uid, nid)).fetchone()[0]
                    counts[k] = counts.get(k, 0) + 1
                raise _Rollback()
        except _Rollback:
            pass
        return counts

    def _make_confirm(self, uid: str, op: str, targets: list[str], epoch: int) -> str:
        body = {"u": uid, "o": op, "t": targets, "e": epoch, "x": time.time() + self.s.confirm_ttl_s}
        raw = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode()).decode()
        return raw + "." + self.token("confirm", raw)[:32]

    def _check_confirm(self, uid: str, tok: str) -> tuple[str, list[str], int]:
        try:
            raw, sig = tok.rsplit(".", 1)
            if not hmac.compare_digest(sig, self.token("confirm", raw)[:32]):
                raise ValueError
            body = json.loads(base64.urlsafe_b64decode(raw.encode()))
        except Exception as e:
            raise Invalid("malformed confirmation token") from e
        if body["u"] != uid:
            raise ClearError("token belongs to another user")
        if time.time() > body["x"]:
            raise Conflict("confirmation token expired")
        if int(body["e"]) != self.epoch(uid):
            raise Conflict("memory changed since the request was resolved; resolve again")
        return body["o"], body["t"], int(body["e"])

    def forget(self, uid: str, operation_id: str, confirmation_token: str, cleanup: bool = True) -> dict:
        prior = self.operation(uid, operation_id, missing_ok=True)
        if prior is not None:
            return prior
        op, targets, _ = self._check_confirm(uid, confirmation_token)
        return self.revoke(uid, targets, operation_id, op_type=op, cleanup=cleanup)

    def _expand_targets(self, conn, uid: str, targets: list[str], op: str) -> list[str]:
        out = list(targets)
        if op == FORGET_CLAIM:
            keys = [r[0] for r in conn.execute(
                "SELECT DISTINCT claim_key FROM nodes WHERE uid=? AND claim_key IS NOT NULL AND id IN (%s)"
                % ",".join("?" * len(targets)), [uid, *targets])]
            for k in keys:   # every version of the claim
                out += [r[0] for r in conn.execute("SELECT id FROM nodes WHERE uid=? AND claim_key=?", (uid, k))]
            # invalidate the source fragments that contain the claim
            for t in list(out):
                for g in prov.parents_of(conn, uid, t).values():
                    for p in g:
                        r = conn.execute("SELECT kind FROM nodes WHERE uid=? AND id=?", (uid, p)).fetchone()
                        if r and r[0] == "source":
                            out.append(p)
        return list(dict.fromkeys(out))

    def revoke(self, uid: str, targets: Sequence[str], operation_id: str, op_type: str = FORGET_SOURCE,
               cleanup: bool = True) -> dict:
        """Logical revocation: epoch++, closure, rules, jobs, audit; one transaction."""
        if not targets:
            raise Invalid("no targets")
        t0 = time.perf_counter()
        with self.ulock(uid):
            prior = self.operation(uid, operation_id, missing_ok=True)
            if prior is not None:
                return prior
            with self.store.tx() as conn:
                self.store.ensure_user(conn, uid)
                known = self.store.states(uid, targets)
                if len(known) != len(set(targets)):
                    raise NotFound("some targets do not belong to this user")
                tg = self._expand_targets(conn, uid, list(targets), op_type)
                epoch = self.store.bump_epoch(conn, uid)
                cres = self._closure(conn, uid, tg)
                changed, broken = cres.changed, cres.broken
                # primary-key lookups only (a predicate on kind/event_id lets SQLite pick a scan)
                tg_rows = [tuple(r) for i in range(0, len(tg), 500) for r in conn.execute(
                    "SELECT id, kind, event_id, claim_key FROM nodes WHERE uid=? AND id IN (%s)"
                    % ",".join("?" * len(tg[i:i + 500])), [uid, *tg[i:i + 500]])]
                ev_ids = sorted({r[2] for r in tg_rows if r[1] == "source" and r[2] is not None})
                if self.s.replay_registry:
                    conn.executemany("UPDATE events SET status='REVOKED' WHERE uid=? AND event_id=?",
                                     [(uid, e) for e in ev_ids])
                else:   # naive deletion baseline: registry row disappears -> replay is re-accepted
                    conn.executemany("DELETE FROM events WHERE uid=? AND event_id=?", [(uid, e) for e in ev_ids])
                max_seq = int(conn.execute("SELECT max_seq FROM users WHERE uid=?", (uid,)).fetchone()[0])
                rules = [(uid, operation_id, self.token(uid, "node", t), epoch, max_seq, "ACTIVE") for t in tg]
                keys = sorted({r[3] for r in tg_rows if r[3] is not None})
                rules += [(uid, operation_id, self.token(uid, "claim", k), epoch, max_seq, "ACTIVE") for k in keys]
                conn.executemany("INSERT OR IGNORE INTO revocations(uid, op_id, scope_token, epoch, cutoff_seq, status) "
                                 "VALUES (?,?,?,?,?,?)", rules)
                jobs = [(uid, operation_id, n, "PENDING") for n in changed]
                jobs += [(uid, operation_id, f"{n}#g{g}", "PENDING") for n, g in broken]
                conn.executemany("INSERT OR IGNORE INTO jobs(uid, op_id, node_id, status) VALUES (?,?,?,?)", jobs)
                self._purge_cache(conn, uid, changed)
                conn.execute("INSERT INTO operations(uid, op_id, op_type, epoch, logical_status, purge_status, "
                             "n_targets, n_closure, created, committed) VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (uid, operation_id, op_type, epoch, "LOGICALLY_REVOKED", "PENDING",
                              len(tg), len(changed) - len(tg), _now(), _now()))
                # journal is written before COMMIT: a crash in between fails closed
                ev_seqs = {} if not self.s.replay_registry else {
                    r[0]: int(r[1]) for r in conn.execute(
                        "SELECT event_id, seq FROM events WHERE uid=? AND event_id IN (%s)" % ",".join("?" * len(ev_ids)),
                        [uid, *ev_ids])} if ev_ids else {}
                self._journal({"uid": uid, "op_id": operation_id, "op_type": op_type, "targets": tg,
                               "event_ids": ev_ids if self.s.replay_registry else [], "event_seqs": ev_seqs,
                               "max_seq": max_seq, "epoch": epoch,
                               "alt": self.s.alt_support, "prov": self.s.provenance})
            self.last_commit = time.perf_counter()        # revocation is durable from here
            self.cache.bump(uid)
            commit_ms = (time.perf_counter() - t0) * 1000
        res = {"operation_id": operation_id, "epoch": epoch, "logical_status": "LOGICALLY_REVOKED",
               "purge_status": "PENDING", "n_targets": len(tg), "n_closure": len(changed) - len(tg),
               "commit_ms": commit_ms, "closure_ids": changed, "n_broken_expr": len(broken),
               "n_repointed": len(cres.repointed), "memberships_scanned": cres.memberships_scanned}
        if cleanup:
            try:
                c = self.cleanup(uid, operation_id)
                res["purge_status"] = c["purge_status"]
                res["n_rebuilt"] = c["n_rebuilt"]
                res["cleanup_ms"] = c["cleanup_ms"]
            except Exception:
                res["purge_status"] = "PENDING"
        return res

    def _closure(self, conn, uid: str, targets: Sequence[str]):
        return prov.closure(conn, uid, targets, alt_support=self.s.alt_support, provenance=self.s.provenance,
                            atomic=self.s.atomic_content, expr_propagation=self.s.expr_propagation)

    def _purge_cache(self, conn, uid: str, changed: Sequence[str]) -> None:
        """With the fence every cached answer of the user is dropped (it is also keyed by
        epoch).  Without it (ablation A3) only entries whose recorded evidence ids
        intersect the closure are dropped, which is what a non-fenced cache would do."""
        if self.s.epoch_fence:
            conn.execute("DELETE FROM cache WHERE uid=?", (uid,))
            return
        ch = set(changed)
        for r in conn.execute("SELECT ckey, evidence FROM cache WHERE uid=?", (uid,)).fetchall():
            if ch.intersection(json.loads(r["evidence"] or "[]")):
                conn.execute("DELETE FROM cache WHERE uid=? AND ckey=?", (uid, r["ckey"]))

    # ------------------------------------------------------------ cleanup
    def cleanup(self, uid: str, operation_id: str) -> dict:
        """Physical purge of payloads, vectors, expressions and caches; rebuild summaries."""
        t0 = time.perf_counter()
        rebuilt = 0
        with self.ulock(uid):
            with self.store.tx() as conn:
                jobs = [r[0] for r in conn.execute("SELECT node_id FROM jobs WHERE uid=? AND op_id=? AND status!='COMPLETE'",
                                                   (uid, operation_id))]
                conn.execute("UPDATE jobs SET attempts=attempts+1 WHERE uid=? AND op_id=?", (uid, operation_id))
            if not jobs:
                op = self.operation(uid, operation_id)
                return {"purge_status": op["purge_status"], "n_rebuilt": 0, "cleanup_ms": 0.0}
            if self.s.fail_cleanup:
                raise RuntimeError("injected cleanup failure")
            with self.store.tx() as conn:
                summaries = []
                for j in jobs:
                    if "#g" in j:
                        nid, g = j.rsplit("#g", 1)
                        self._purge_expression(conn, uid, nid, int(g))
                        continue
                    r = conn.execute("SELECT kind, state FROM nodes WHERE uid=? AND id=?", (uid, j)).fetchone()
                    if r is None or r["state"] not in DENIED_STATES:
                        continue
                    conn.execute("UPDATE nodes SET payload=NULL, vector=NULL, nbytes=0 WHERE uid=? AND id=?", (uid, j))
                    conn.execute("UPDATE expressions SET text=NULL, vector=NULL WHERE uid=? AND node_id=?", (uid, j))
                    if r["kind"] == "summary":
                        summaries.append(j)
                if self.s.rebuild_summaries:
                    summaries.sort(key=lambda x: conn.execute("SELECT topo FROM nodes WHERE uid=? AND id=?",
                                                              (uid, x)).fetchone()[0])
                    for sid in summaries:
                        if self._rebuild_summary(conn, uid, sid):
                            rebuilt += 1
                self._purge_cache(conn, uid, [j.split("#g")[0] for j in jobs])
                # verification before completion
                left = conn.execute(
                    "SELECT COUNT(*) FROM nodes WHERE uid=? AND state IN ('REVOKED','INVALID') AND "
                    "(payload IS NOT NULL OR vector IS NOT NULL) AND id IN (%s)" % ",".join("?" * len(jobs)),
                    [uid, *jobs]).fetchone()[0]
                left += conn.execute("SELECT COUNT(*) FROM expressions WHERE uid=? AND dead=1 AND text IS NOT NULL",
                                     (uid,)).fetchone()[0]
                if left:
                    raise RuntimeError("cleanup verification failed")
                conn.execute("UPDATE jobs SET status='COMPLETE' WHERE uid=? AND op_id=?", (uid, operation_id))
                conn.execute("UPDATE operations SET purge_status='COMPLETE', purged=?, n_rebuilt=n_rebuilt+? "
                             "WHERE uid=? AND op_id=?", (_now(), rebuilt, uid, operation_id))
            self.cache.bump(uid)
        try:
            self.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        return {"purge_status": "COMPLETE", "n_rebuilt": rebuilt,
                "cleanup_ms": (time.perf_counter() - t0) * 1000}

    def retry_pending(self, uid: str) -> list[dict]:
        ops = [r[0] for r in self.store.read("SELECT op_id FROM operations WHERE uid=? AND purge_status!='COMPLETE'", (uid,))]
        return [self.cleanup(uid, o) for o in ops]

    def _purge_expression(self, conn, uid: str, nid: str, g: int) -> None:
        """Idempotent: clear a dead expression and make sure a surviving node serves an alive one
        (in the default atomic mode this already happened inside the revocation transaction)."""
        conn.execute("UPDATE expressions SET text=NULL, vector=NULL, dead=1 WHERE uid=? AND node_id=? AND group_id=?",
                     (uid, nid, g))
        r = conn.execute("SELECT state FROM nodes WHERE uid=? AND id=?", (uid, nid)).fetchone()
        if r is None or r[0] in DENIED_STATES:
            return
        res = prov.ClosureResult()
        prov._repoint(conn, uid, nid, prov.alive_groups(conn, uid, nid), res)

    # ------------------------------------------------------------ query
    def _cache_key(self, uid: str, question: str, top_k: int, epoch: int) -> str:
        mc = self.llm.config_id() if self.llm else "none"
        ep = str(epoch) if self.s.epoch_fence else "*"
        return self.token(uid, ep, hashlib.sha256(question.encode()).hexdigest(), mc, str(top_k))

    def retrieve(self, uid: str, question: str, top_k: Optional[int] = None, now: Optional[float] = None,
                 kinds: Optional[Sequence[str]] = None, qv: Optional[np.ndarray] = None,
                 track: Optional[bool] = None) -> tuple[int, list[Hit]]:
        top_k = self._bound_k(top_k)
        epoch = self.epoch(uid)
        if qv is None:
            qv = self.embed([question])[0]
        hits = self.retriever.search(uid, qv, top_k=top_k, now=now, kinds=kinds,
                                     include_superseded=self.s.historical_retrieval)
        if (self.s.track_access if track is None else track) and hits:
            self._touch(uid, [h.id for h in hits], now)
        return epoch, hits

    def _bound_k(self, top_k: Optional[int]) -> int:
        k = self.s.top_k if top_k is None else int(top_k)
        if k < 1 or k > self.s.max_top_k:
            raise Invalid(f"top_k must be in [1, {self.s.max_top_k}]")
        return k

    def _touch(self, uid: str, ids: list[str], now: Optional[float]) -> None:
        t = _now() if now is None else now
        with self.store.tx() as conn:
            conn.executemany("UPDATE nodes SET hits=hits+1, accessed=? WHERE uid=? AND id=? AND state='ACTIVE'",
                             [(t, uid, i) for i in ids])

    def query(self, uid: str, question: str, top_k: Optional[int] = None, now: Optional[float] = None,
              generate: bool = True, kinds: Optional[Sequence[str]] = None) -> QueryResult:
        """Synchronous query with the epoch commit fence (used by the CLI and harness)."""
        if not question or not question.strip():
            raise Invalid("query must be non-empty")
        top_k = self._bound_k(top_k)
        qv = self.embed([question])[0]
        for attempt in range(2):
            epoch0 = self.epoch(uid)
            ck = self._cache_key(uid, question, top_k, epoch0)
            if generate and self.s.cache_enabled:
                c = self.store.read1("SELECT answer, evidence, epoch FROM cache WHERE uid=? AND ckey=?", (uid, ck))
                if c is not None and (not self.s.epoch_fence or int(c["epoch"]) == epoch0):
                    return QueryResult(c["answer"], json.loads(c["evidence"]), epoch0, cached=True, retries=attempt)
            _, hits = self.retrieve(uid, question, top_k, now, kinds, qv=qv, track=False)
            answer = None
            if generate:
                if self.llm is None:
                    raise Unavailable("no LLM configured")
                ev = evidence_records(hits)
                try:
                    answer = self.llm.generate(build_messages(question, ev)).strip() if hits else ABSTAIN
                except LLMUnavailable as e:
                    raise Unavailable(f"LLM unavailable: {e}") from e
            if self.after_generate is not None:
                self.after_generate(uid)
            ok, epoch = self._publish(uid, epoch0, hits, question, answer, top_k, ck, now)
            if ok:
                return QueryResult(answer, [h.id for h in hits], epoch, hits=hits, retries=attempt)
        raise Conflict("memory changed during generation twice; retry the query")

    async def aquery(self, uid: str, question: str, top_k: Optional[int] = None,
                     generate: bool = True) -> QueryResult:
        """Async variant for the API: generation does not hold the user lock."""
        import asyncio
        if not question or not question.strip():
            raise Invalid("query must be non-empty")
        top_k = self._bound_k(top_k)
        qv = await asyncio.to_thread(lambda: self.embed([question])[0])
        for attempt in range(2):
            epoch0 = self.epoch(uid)
            ck = self._cache_key(uid, question, top_k, epoch0)
            if generate and self.s.cache_enabled:
                c = self.store.read1("SELECT answer, evidence, epoch FROM cache WHERE uid=? AND ckey=?", (uid, ck))
                if c is not None and (not self.s.epoch_fence or int(c["epoch"]) == epoch0):
                    return QueryResult(c["answer"], json.loads(c["evidence"]), epoch0, cached=True, retries=attempt)
            _, hits = self.retrieve(uid, question, top_k, None, None, qv=qv, track=False)
            answer = None
            if generate:
                if self.llm is None:
                    raise Unavailable("no LLM configured")
                ev = evidence_records(hits)
                try:
                    answer = (await self.llm.agenerate(build_messages(question, ev))).strip() if hits else ABSTAIN
                except LLMUnavailable as e:
                    raise Unavailable(f"LLM unavailable: {e}") from e
            if self.after_generate is not None:
                r = self.after_generate(uid)
                if asyncio.iscoroutine(r):
                    await r
            ok, epoch = await asyncio.to_thread(self._publish, uid, epoch0, hits, question, answer, top_k, ck, None)
            if ok:
                return QueryResult(answer, [h.id for h in hits], epoch, hits=hits, retries=attempt)
        raise Conflict("memory changed during generation twice; retry the query")

    def _publish(self, uid, epoch0, hits, question, answer, top_k, ck, now) -> tuple[bool, int]:
        """Linearisation point: under the per-user lock, re-read the epoch and validate ids."""
        with self.ulock(uid):
            epoch1 = self.epoch(uid)
            if self.s.epoch_fence:
                if epoch1 != epoch0:
                    return False, epoch1
                ids = [h.id for h in hits]
                if ids:
                    st = self.store.states(uid, ids)
                    if any(st.get(i) != "ACTIVE" for i in ids):
                        return False, epoch1
            if self.s.track_access and hits:
                self._touch(uid, [h.id for h in hits], now)
            if answer is not None and self.s.cache_enabled:
                with self.store.tx() as conn:
                    conn.execute("INSERT OR REPLACE INTO cache(uid, ckey, epoch, answer, evidence, created) "
                                 "VALUES (?,?,?,?,?,?)",
                                 (uid, ck, epoch0, answer, json.dumps([h.id for h in hits]), _now()))
            self.last_publish = time.perf_counter()      # linearisation point (inside the lock)
            return True, epoch1

    # ------------------------------------------------------------ budget
    def _maybe_compact(self, uid: str) -> None:
        if self.s.budget_bytes > 0 and self.store.active_bytes(uid, self.s.metadata_bytes) > self.s.budget_bytes:
            self.compact(uid, self.s.budget_bytes)

    def compact(self, uid: str, budget: Optional[int] = None, policy: str = "utility",
                now: Optional[float] = None, protected_kinds: Sequence[str] = ()) -> dict:
        budget = self.s.budget_bytes if budget is None else int(budget)
        if budget <= 0:
            raise Invalid("budget must be positive")
        t = _now() if now is None else now
        rows = self.store.read("SELECT id, kind, nbytes, created, accessed, hits, importance, pinned, vector "
                               "FROM nodes WHERE uid=? AND state='ACTIVE'", (uid,))
        dep = {r[0]: int(r[1]) for r in self.store.read(
            "SELECT s.parent, COUNT(DISTINCT s.child) FROM supports s JOIN nodes n ON n.uid=s.uid AND n.id=s.child "
            "WHERE s.uid=? AND n.state='ACTIVE' GROUP BY s.parent", (uid,))}
        par: dict[str, list] = {}
        for c, p in self.store.read("SELECT child, parent FROM supports WHERE uid=?", (uid,)):
            par.setdefault(c, []).append(p)
        stats = [NodeStat(r["id"], int(r["nbytes"]), float(r["created"]), r["accessed"], int(r["hits"]),
                          float(r["importance"]), bool(r["pinned"]), dep.get(r["id"], 0),
                          from_blob(r["vector"], self.s.embed_dim) if r["vector"] else None,
                          par.get(r["id"], []), protected=r["kind"] in protected_kinds)
                 for r in rows]
        w = Weights(self.s.w_r, self.s.w_f, self.s.w_s, self.s.w_d, self.s.w_n, self.s.tau_days, self.s.F, self.s.D)
        res = select_evictions(stats, budget, t, policy, w, self.s.metadata_bytes)
        op_id = "compact-" + uuid.uuid4().hex[:12]
        cost = {x.id: x.bytes for x in stats}
        with self.ulock(uid), self.store.tx() as conn:
            if res.evicted:
                self.store.bump_epoch(conn, uid)
            for nid in res.evicted:
                conn.execute("UPDATE nodes SET state='EVICTED', payload=NULL, vector=NULL, nbytes=0 "
                             "WHERE uid=? AND id=? AND state='ACTIVE'", (uid, nid))
                conn.execute("UPDATE expressions SET text=NULL, vector=NULL WHERE uid=? AND node_id=?", (uid, nid))
                conn.execute("INSERT INTO evictions(uid, node_id, op_id, utility, bytes, policy, at) VALUES (?,?,?,?,?,?,?)",
                             (uid, nid, op_id, res.utilities[nid], cost[nid], policy, t))
            conn.execute("DELETE FROM cache WHERE uid=?", (uid,))
        self.cache.bump(uid)
        return {"operation_id": op_id, "evicted": len(res.evicted), "feasible": res.feasible,
                "active_bytes_before": res.start_bytes, "active_bytes_after": res.end_bytes,
                "budget": budget, "policy": policy, "evicted_ids": res.evicted}

    # ------------------------------------------------------------ audit
    def operation(self, uid: str, op_id: str, missing_ok: bool = False) -> Optional[dict]:
        r = self.store.read1("SELECT * FROM operations WHERE uid=? AND op_id=?", (uid, op_id))
        if r is None:
            if missing_ok:
                return None
            raise NotFound("unknown operation")
        jobs = self.store.read1("SELECT COUNT(*) AS n, SUM(status='COMPLETE') AS c FROM jobs WHERE uid=? AND op_id=?",
                                (uid, op_id))
        return {"operation_id": op_id, "op_type": r["op_type"], "epoch": r["epoch"],
                "logical_status": r["logical_status"], "purge_status": r["purge_status"],
                "n_targets": r["n_targets"], "n_closure": r["n_closure"], "n_rebuilt": r["n_rebuilt"],
                "jobs_total": int(jobs["n"] or 0), "jobs_complete": int(jobs["c"] or 0),
                "created": r["created"], "committed": r["committed"], "purged": r["purged"]}

    def list_nodes(self, uid: str, state: Optional[str] = None, kind: Optional[str] = None,
                   limit: int = 200, offset: int = 0) -> list[dict]:
        q = "SELECT id, kind, state, payload, scope, created, version, claim_key, hits FROM nodes WHERE uid=?"
        a: list[Any] = [uid]
        if state:
            q += " AND state=?"
            a.append(state)
        if kind:
            q += " AND kind=?"
            a.append(kind)
        q += " ORDER BY created DESC, id LIMIT ? OFFSET ?"
        a += [int(limit), int(offset)]
        out = []
        for r in self.store.read(q, a):
            visible = r["state"] in ("ACTIVE", "SUPERSEDED")
            out.append({"id": r["id"], "kind": r["kind"], "state": r["state"], "scope": r["scope"],
                        "created": r["created"], "version": r["version"], "hits": r["hits"],
                        "text": r["payload"] if visible else None})
        return out

    def stats(self, uid: str) -> dict:
        rows = self.store.read("SELECT kind, state, COUNT(*) AS n FROM nodes WHERE uid=? GROUP BY kind, state", (uid,))
        return {"epoch": self.epoch(uid), "counts": [dict(r) for r in rows],
                "active_bytes": self.store.active_bytes(uid, self.s.metadata_bytes)}


def gist(text: str, limit: int = 220) -> str:
    """First sentence of a turn (speaker prefix kept), used for extractive digests."""
    t = " ".join((text or "").split())
    m = re.search(r"(?<=[.!?])\s", t[20:])
    if m:
        t = t[:20 + m.start()]
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + "..."


def digest_text(turns: Sequence[str]) -> str:
    """Extractive session digest: the first sentence of each turn, in order."""
    return " | ".join(gist(t) for t in turns if t and t.strip())


def evidence_records(hits: Sequence[Hit]) -> list[Evidence]:
    """Verified hits -> prompt records, oldest first, each with its calendar date."""
    import datetime as _dt
    out = []
    for h in sorted(hits, key=lambda x: (x.created, x.id)):
        when = _dt.datetime.fromtimestamp(h.created, _dt.timezone.utc).strftime("%d %B %Y").lstrip("0")
        out.append(Evidence(h.id, h.kind, h.text, when))
    return out


def _val_of(stored: Optional[str]) -> str:
    if stored is None:
        return ""
    parts = stored.split("\x1e")
    return parts[1].strip().lower() if len(parts) > 1 else ""
