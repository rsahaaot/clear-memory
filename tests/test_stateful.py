"""Randomised interleavings of ingestion, derivation, summary building, supersession,
revocation, cleanup failure/retry, eviction, restart and backup restore.

After every step the following invariants are checked:
  S1 content invariant (provenance.check_content_invariant)
  S2 every node ever targeted by a revocation is REVOKED, also after restart and restore
  S3 retrieval returns only ACTIVE nodes whose served expression is alive
  S4 replaying the event id of a revoked source is rejected
  S5 no cached answer survives a revocation (cache rows only for the current epoch)
"""
from __future__ import annotations

import itertools
import shutil
import tempfile
from pathlib import Path

import hypothesis.strategies as st
from hypothesis import HealthCheck, settings
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from app import provenance as prov
from app.config import load_settings
from app.controller import Conflict, ClearMemory

# verbatim LoCoMo conv-26 session-1 turns
POOL = [
    "I went to a LGBTQ support group yesterday and it was so powerful.",
    "The transgender stories were so inspiring! I was so happy and thankful for all the support.",
    "The support group has made me feel accepted and given me courage to embrace myself.",
    "Gonna continue my edu and check out career options, which is pretty exciting!",
    "I'm keen on counseling or working in mental health - I'd love to support those with similar issues.",
    "Yeah, I painted that lake sunrise last year! It's special to me.",
    "Hey Caroline! Good to see you! I'm swamped with the kids & work. What's up with you? Anything new?",
]
U = "u"
_ids = itertools.count()


class Machine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.dir = Path(tempfile.mkdtemp())
        self.s = load_settings(db_path=str(self.dir / "p.db"), llm_backend="none", hmac_key="k",
                               cache_enabled=True)
        self.m = ClearMemory(self.s)
        self.vec = self.m.embed(["state machine node"])[0]
        self.seq = 0
        self.sources, self.derived = [], []
        self.revoked: set = set()
        self.revoked_events: set = set()
        self.backup = None

    def teardown(self):
        try:
            self.m.close()
        except Exception:
            pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def active(self, ids):
        st_ = self.m.store.states(U, ids)
        return [i for i in ids if st_.get(i) == "ACTIVE"]

    # ------------------------------------------------------------ rules
    @rule(t=st.sampled_from(POOL))
    def add_source(self, t):
        self.seq += 1
        ev = f"e{self.seq}"
        r = self.m.add_event(U, ev, self.seq, t, speaker="Caroline", scope=f"S{self.seq % 3}", vector=self.vec)
        self.sources.append((r["source_id"], ev))

    @precondition(lambda self: len(self.sources) >= 1)
    @rule(data=st.data(), ngroups=st.integers(1, 3))
    def derive(self, data, ngroups):
        pool = self.active([s for s, _ in self.sources] + self.derived)
        if not pool:
            return
        groups = [data.draw(st.lists(st.sampled_from(pool), min_size=1, max_size=3, unique=True)) for _ in range(ngroups)]
        kind = data.draw(st.sampled_from(["fact", "summary"]))
        nid = self.m.add_derived(U, kind, f"derived {next(_ids)}", groups, scope=f"S{len(self.derived) % 3}",
                                 vector=self.vec)
        with self.m.store.tx() as c:
            for g in range(1, ngroups):
                c.execute("UPDATE expressions SET text=? WHERE uid=? AND node_id=? AND group_id=?",
                          (f"derived {nid} wording {g}", U, nid, g))
        self.derived.append(nid)

    @rule(v=st.sampled_from(["Boston", "Lyon", "Paris"]))
    def supersede(self, v):
        self.seq += 1
        self.m.add_event(U, f"e{self.seq}", self.seq, f"I live in {v}.", vector=self.vec,
                         claims=[{"text": f"Caroline lives in {v}", "key": "caroline|lives_in|", "value": v}])

    @precondition(lambda self: len(self.sources) + len(self.derived) > 0)
    @rule(data=st.data(), fail=st.booleans())
    def revoke(self, data, fail):
        pool = self.active([s for s, _ in self.sources] + self.derived)
        if not pool:
            return
        tg = data.draw(st.lists(st.sampled_from(pool), min_size=1, max_size=2, unique=True))
        self.m.s.fail_cleanup = fail
        self.m.revoke(U, tg, f"op{next(_ids)}")
        self.m.s.fail_cleanup = False
        self.revoked |= set(tg)
        self.revoked_events |= {ev for s, ev in self.sources if s in tg}

    @rule()
    def retry_cleanup(self):
        self.m.retry_pending(U)

    @rule()
    def query(self):
        try:
            self.m.query(U, "Where did Caroline go?", 4, generate=False)
        except Conflict:
            pass

    @rule(frac=st.floats(0.3, 0.9))
    def compact(self, frac):
        b = int(self.m.store.active_bytes(U, self.s.metadata_bytes) * frac)
        if b > 0:
            self.m.compact(U, b)

    @rule()
    def restart(self):
        self.m.close()
        self.m = ClearMemory(self.s)

    @rule()
    def take_backup(self):
        self.m.store.read1("PRAGMA wal_checkpoint(TRUNCATE)")
        self.backup = (self.dir / "backup.db")
        shutil.copy(self.dir / "p.db", self.backup)

    @precondition(lambda self: self.backup is not None)
    @rule()
    def restore_backup(self):
        self.m.close()
        for suf in ("", "-wal", "-shm"):
            (self.dir / ("p.db" + suf)).unlink(missing_ok=True)
        shutil.copy(self.backup, self.dir / "p.db")
        self.m = ClearMemory(self.s)          # journal replay before serving
        self.m.retry_pending(U)
        # sources added after the backup are gone; keep the model consistent
        known = self.m.store.states(U, [s for s, _ in self.sources] + self.derived)
        self.sources = [(s, e) for s, e in self.sources if s in known]
        self.derived = [d for d in self.derived if d in known]
        mx = self.m.store.read1("SELECT max_seq FROM users WHERE uid=?", (U,))
        self.seq = max(self.seq, int(mx[0]) if mx else 0)

    # ------------------------------------------------------------ invariants
    @invariant()
    def content_invariant(self):
        with self.m.store.tx() as c:
            assert prov.check_content_invariant(c, U) == []

    @invariant()
    def revoked_stay_revoked(self):
        st_ = self.m.store.states(U, list(self.revoked))
        for n, s in st_.items():
            assert s == "REVOKED", (n, s)

    @invariant()
    def retrieval_only_eligible(self):
        _, hits = self.m.retrieve(U, "Caroline support group career painting", 16, track=False)
        st_ = self.m.store.states(U, [h.id for h in hits])
        assert all(st_[h.id] == "ACTIVE" for h in hits)
        assert not ({h.id for h in hits} & self.revoked)

    @invariant()
    def replay_rejected(self):
        for ev in list(self.revoked_events)[:3]:
            try:
                self.m.add_event(U, ev, 10 ** 6, "replayed content", vector=self.vec)
                raise AssertionError("replay of a revoked event was accepted")
            except Conflict:
                pass

    @invariant()
    def cache_is_current(self):
        e = self.m.epoch(U)
        rows = self.m.store.read("SELECT epoch FROM cache WHERE uid=?", (U,))
        assert all(int(r[0]) == e for r in rows)


Machine.TestCase.settings = settings(max_examples=40, stateful_step_count=30, deadline=None,
                                     suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
TestInterleavings = Machine.TestCase
