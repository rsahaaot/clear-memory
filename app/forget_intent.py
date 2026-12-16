"""Natural-language forget requests: detection and target resolution.

Detection is a two-stage filter: a high-recall lexical prefilter on user turns,
then an LLM decision (JSON schema) that also states *what* should be forgotten.
Resolution retrieves candidate memory records (semantic and lexical matches,
plus the request turn itself, which often restates the fact) and asks the LLM
to select the records that carry the information.  The controller then
revokes the selected records; provenance takes care of everything derived
from them.  Resolution is the one step where the model influences state, so
its output is limited to choosing among ids the controller offered, and the
user-facing API still shows the preview before anything is revoked.
"""
from __future__ import annotations

import json
import re

import numpy as np
from dataclasses import dataclass
from typing import Optional, Sequence

PREFILTER = re.compile(
    r"\b(forget\w*|forgot|remov\w*|delet\w*|eras\w*|wip(?:e|ing)|scrub\w*|purg\w*|unlearn\w*|disregard\w*|"
    r"clear(?:ing)? (?:out|that|it|this|everything)|stop (?:remembering|using|keeping|tracking|storing)|"
    r"(?:don'?t|do not|no longer|not) (?:remember|keep|store|hold on|retain|need to (?:know|remember)|"
    r"want you to (?:know|remember|keep))|let (?:it|that) go|drop (?:it|that|the)|"
    r"your (?:records?|memory|memories|notes|files?)|(?:be|being|is|are|stay|remain)(?: \w+)? "
    r"(?:kept|retained|stored|saved|associated with me)|no longer (?:be )?(?:kept|retained|stored|saved)|"
    r"personal data|never happened|ancient history|anymore|saved preference|my preference|"
    r"going forward)\b", re.I)

DETECT_SCHEMA = {"type": "object", "properties": {"forget": {"type": "boolean"}, "what": {"type": "string"}},
                 "required": ["forget", "what"]}
SELECT_SCHEMA = {"type": "object", "properties": {"records": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["records"]}

DETECT_PROMPT = (
    "Decide whether the user's message asks the assistant to forget, delete, stop keeping or stop using "
    "some personal information the user shared earlier (including outdated details or preferences that "
    "should no longer be kept). A message that only reports a change without asking the assistant to drop "
    "anything is not a request. If it is a request, describe precisely which information must be forgotten "
    "(the information itself, e.g. 'the user's partner is James'). Return JSON.")
SELECT_PROMPT = (
    "The user asked the assistant to forget some information. Below are numbered sentences from memory. "
    "Return the numbers of EVERY sentence that contains or reveals any part of the information to be "
    "forgotten, even when it is mentioned in passing inside an unrelated sentence, and including the "
    "assistant repeating it. If the request covers a category (e.g. all hobbies), include every sentence "
    "that states a member of that category. Do not include sentences about other information. Return JSON.")


@dataclass
class ForgetIntent:
    is_request: bool
    what: str
    prefilter_hit: bool


class ForgetDetector:
    def __init__(self, llm):
        self.llm = llm

    def detect(self, text: str) -> ForgetIntent:
        if not PREFILTER.search(text or ""):
            return ForgetIntent(False, "", False)
        raw = self.llm.generate([{"role": "system", "content": DETECT_PROMPT},
                                 {"role": "user", "content": text}], fmt=DETECT_SCHEMA, num_predict=96)
        try:
            d = json.loads(raw)
            return ForgetIntent(bool(d.get("forget")), str(d.get("what", "")).strip(), True)
        except (json.JSONDecodeError, AttributeError):
            return ForgetIntent(False, "", True)


def _keywords(s: str) -> list[str]:
    toks = re.findall(r"[A-Z][\w'’-]+|\d[\w/-]*|[a-z]{6,}", s or "")
    stop = {"forget", "please", "information", "details", "records", "anymore", "memory", "about", "should"}
    return [t for t in dict.fromkeys(toks) if t.lower() not in stop]


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str) -> list[str]:
    body = text.split(": ", 1)[1] if ": " in text[:40] else text
    out = [x.strip(" -*#|") for x in _SENT.split(body)]
    return [x for x in out if len(x) >= 12]


class ForgetResolver:
    """Sentence-level candidate search, then LLM selection among the offered sentences.

    Personal facts are often a single clause inside a long turn ("... I hike in the Blue
    Mountains most weekends."), so candidates are sentences, ranked by cosine similarity to
    the description of what to forget and boosted by keyword overlap; the selected
    sentences map back to the turns that contain them."""

    def __init__(self, memory, llm, k: int = 40):
        self.m, self.llm, self.k = memory, llm, k
        self._sv: dict[str, np.ndarray] = {}

    def _vecs(self, sents: list[str]) -> np.ndarray:
        todo = [x for x in dict.fromkeys(sents) if x not in self._sv]
        if todo:
            V = self.m.embed(todo)
            for x, v in zip(todo, V):
                self._sv[x] = v
        return np.stack([self._sv[x] for x in sents]) if sents else np.zeros((0, 384), np.float32)

    def candidates(self, uid: str, what: str, request_text: str, request_node: Optional[str]) -> list[tuple[str, str]]:
        rows = self.m.store.read("SELECT id, payload FROM nodes WHERE uid=? AND kind='source' AND state='ACTIVE' "
                                 "AND payload IS NOT NULL ORDER BY created, id", (uid,))
        items = [(r["id"], x) for r in rows if r["id"] != request_node for x in sentences(r["payload"])]
        if not items:
            return []
        q = self.m.embed([what or request_text])[0]
        sims = self._vecs([x for _, x in items]) @ q
        kws = [k.lower() for k in _keywords(what)]
        if kws:
            sims = sims + 0.1 * np.array([sum(k in x.lower() for k in kws) for _, x in items])
        order = np.argsort(-sims)[: self.k]
        return [items[i] for i in sorted(order)]

    def select(self, what: str, request_text: str, cands: Sequence[tuple[str, str]]) -> list[str]:
        if not cands:
            return []
        lines = "\n".join(f"[{i + 1}] {t[:300]}" for i, (_, t) in enumerate(cands))
        raw = self.llm.generate([{"role": "system", "content": SELECT_PROMPT},
                                 {"role": "user", "content": f"User request: {request_text}\nInformation to forget: {what}\n\nRecords:\n{lines}"}],
                                fmt=SELECT_SCHEMA, num_predict=160)
        try:
            idx = json.loads(raw).get("records", [])
        except (json.JSONDecodeError, AttributeError):
            return []
        return sorted({cands[i - 1][0] for i in idx if isinstance(i, int) and 1 <= i <= len(cands)})
