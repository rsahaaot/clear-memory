"""Loaders for the public benchmarks used in the evaluation.

LoCoMo  : Maharana et al., ACL 2024  (snap-research/locomo, data/locomo10.json)
LongMemEval: Wu et al., ICLR 2025   (huggingface xiaowu0162/longmemeval-cleaned)

Nothing here generates data: every text, date, evidence id, observation and
summary comes from the released files.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOCOMO_CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


@dataclass
class Turn:
    dia_id: str
    session: int
    speaker: str
    text: str
    time: float

    def body(self) -> str:
        return f"{self.speaker}: {self.text}"


@dataclass
class Observation:
    key: str
    session: int
    speaker: str
    text: str
    evidence: list


@dataclass
class QA:
    qid: str
    question: str
    answer: str
    evidence: list
    category: int


@dataclass
class Conversation:
    sample_id: str
    speakers: tuple
    turns: list
    observations: list
    summaries: dict          # session -> text
    session_time: dict       # session -> epoch seconds
    qa: list
    dropped_qa: int = 0

    def turns_by_session(self) -> dict:
        out: dict = {}
        for t in self.turns:
            out.setdefault(t.session, []).append(t)
        return out


def _ts(s: str) -> float:
    return dt.datetime.strptime(s.strip(), "%I:%M %p on %d %B, %Y").replace(
        tzinfo=dt.timezone.utc).timestamp()


def _ids(e) -> list:
    raw = e if isinstance(e, list) else [e]
    out = []
    for x in raw:
        out += [p.strip() for p in re.split(r"[,;]", str(x)) if p.strip()]
    return out


def load_locomo(path: str | Path) -> list[Conversation]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    convs = []
    for x in data:
        c = x["conversation"]
        turns, stime = [], {}
        k = 1
        while f"session_{k}" in c:
            if not c[f"session_{k}"]:
                k += 1
                continue
            when = _ts(c[f"session_{k}_date_time"])
            stime[k] = when
            for j, t in enumerate(c[f"session_{k}"]):
                text = t["text"]
                if t.get("blip_caption"):
                    text += f" [shares a photo: {t['blip_caption']}]"
                turns.append(Turn(t["dia_id"], k, t["speaker"], text, when + j))   # +j s keeps turn order
            k += 1
        ids = {t.dia_id for t in turns}
        obs = []
        for sk, so in x.get("observation", {}).items():
            s = int(re.findall(r"\d+", sk)[0])
            for speaker, items in so.items():
                for i, o in enumerate(items):
                    ev = [e for e in _ids(o[1]) if e in ids]
                    if ev:
                        obs.append(Observation(f"O{s}:{speaker}:{i}", s, speaker, o[0], ev))
        summ = {}
        for sk, txt in x.get("session_summary", {}).items():
            s = int(re.findall(r"\d+", sk)[0])
            if s in stime:
                summ[s] = txt
        qa, dropped = [], 0
        for i, q in enumerate(x["qa"]):
            if q.get("category") == 5 or "answer" not in q:
                continue                                  # adversarial / unanswerable excluded
            ev = _ids(q.get("evidence", []))
            if not ev or any(e not in ids for e in ev):
                dropped += 1
                continue
            qa.append(QA(f"{x['sample_id']}:q{i}", q["question"], str(q["answer"]), ev, int(q["category"])))
        convs.append(Conversation(x["sample_id"], (c["speaker_a"], c["speaker_b"]), turns, obs, summ, stime,
                                  qa, dropped))
    return convs


@dataclass
class LMEInstance:
    qid: str
    qtype: str
    question: str
    answer: str
    sessions: list          # list of (session_id, date, [ {role, content, has_answer} ])
    answer_session_ids: list


def load_longmemeval(path: str | Path) -> list[LMEInstance]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for x in data:
        sess = list(zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]))
        out.append(LMEInstance(x["question_id"], x["question_type"], x["question"], str(x["answer"]),
                               sess, list(x.get("answer_session_ids", []))))
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
