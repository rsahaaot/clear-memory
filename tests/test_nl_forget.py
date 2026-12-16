"""Natural-language forget pipeline and extractive digest rebuild.

Texts are real LoCoMo turns (conv-26, session 1).  The LLM is replaced by a scripted
double so the tests check the controller logic: the model can only select among the
sentence candidates it was shown, and a digest written from turns is rebuilt from the
turns that survive.
"""
from __future__ import annotations

import json
import re

from app.config import load_settings
from app.controller import ClearMemory, digest_text
from app.forget_intent import PREFILTER, ForgetDetector, ForgetResolver, sentences
from app import provenance as prov
from conftest import T_EDU, T_KIDS, T_PAINT, T_SUPPORT


class Scripted:
    """Detector says 'forget' with a description; selector picks the candidates whose text
    contains a given keyword (and, adversarially, also out-of-range numbers)."""

    def __init__(self, keyword):
        self.keyword = keyword
        self.model = "scripted"

    def generate(self, messages, fmt=None, num_predict=None):
        user = messages[-1]["content"]
        if "Records:" not in user:
            return json.dumps({"forget": True, "what": f"the user's {self.keyword}"})
        picks = [int(n) for n, t in re.findall(r"\[(\d+)\] (.*)", user) if self.keyword in t.lower()]
        return json.dumps({"records": picks + [0, 999]})


def mem(tmp_path, **kw):
    s = load_settings(db_path=str(tmp_path / "m.db"), llm_backend="none", hmac_key="k", **kw)
    return ClearMemory(s, llm=None)


def test_prefilter_examples():
    assert PREFILTER.search("Please forget what I said about my sister.")
    assert PREFILTER.search("I need all of that to no longer be kept in your records.")
    assert not PREFILTER.search(T_SUPPORT)
    assert not PREFILTER.search(T_PAINT)


def test_sentences_split_turns():
    s = sentences("Caroline: " + T_SUPPORT + " " + T_EDU)
    assert len(s) == 2 and s[0].startswith("I went to")


def test_resolver_only_selects_offered_ids(tmp_path):
    m = mem(tmp_path)
    ids = []
    for i, t in enumerate([T_KIDS, T_SUPPORT, T_EDU, T_PAINT]):
        ids.append(m.add_event("u", f"e{i}", i + 1, t, speaker="Caroline")["source_id"])
    other = m.add_event("v", "x1", 1, "I painted a lake sunrise and joined a painting class.", speaker="Mel")["source_id"]
    llm = Scripted("paint")
    it = ForgetDetector(llm).detect("Please forget everything about my painting.")
    assert it.is_request and "paint" in it.what
    res = ForgetResolver(m, llm, k=10)
    cands = res.candidates("u", it.what, "Please forget everything about my painting.", None)
    assert all(c[0] in ids for c in cands)
    chosen = res.select(it.what, "Please forget everything about my painting.", cands)
    assert chosen == [ids[3]]          # out-of-range numbers are ignored, other tenant never offered
    assert other not in chosen


def test_digest_rebuilt_from_surviving_turns(tmp_path):
    m = mem(tmp_path)
    ids = [m.add_event("u", f"e{i}", i + 1, t, speaker="Caroline", scope="S1")["source_id"]
           for i, t in enumerate([T_SUPPORT, T_EDU, T_PAINT])]
    texts = [m.store.node("u", i)["payload"] for i in ids]
    d = m.add_derived("u", "summary", digest_text(texts), [ids], scope="S1")
    r = m.revoke("u", [ids[0]], "op1")
    assert r["purge_status"] == "COMPLETE"
    assert m.store.node("u", d)["state"] == "INVALID" and m.store.node("u", d)["payload"] is None
    succ = m.store.read1("SELECT replaced_by FROM nodes WHERE uid='u' AND id=?", (d,))[0]
    new = m.store.node("u", succ)
    assert new["state"] == "ACTIVE"
    assert "support group" not in new["payload"] and "counseling" in new["payload"] and "lake sunrise" in new["payload"]
    with m.store.tx() as conn:
        assert prov.check_content_invariant(conn, "u") == []
