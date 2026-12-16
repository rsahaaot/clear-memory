"""Claim extraction from user turns with a frozen LLM (Ollama JSON-schema mode).

The extractor keeps only claims that the user asserts, requires an exact
evidence span that occurs in the turn, and normalises (subject, predicate,
scope) into a canonical claim key.  Claims the model cannot ground in the
text are dropped; low-confidence claims are flagged for review.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from .llm import OllamaGateway, LLMUnavailable

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "value": {"type": "string"},
                    "evidence": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["subject", "predicate", "value", "evidence", "confidence"],
            },
        }
    },
    "required": ["claims"],
}

EXTRACT_PROMPT = (
    "You extract memory facts from one chat message. List every atomic fact that the SPEAKER states "
    "about themselves: events they took part in, things they did, own or made, people they know, plans, "
    "interests and preferences. For each fact give: subject (the speaker's name for first-person "
    "statements), predicate (a short faithful relation such as 'attended', 'painted', 'plans to', "
    "'is interested in', 'lives in'), value, evidence (an EXACT substring copied from the message that "
    "states the fact) and confidence between 0 and 1. Keep the speaker's own wording; never upgrade an "
    "intention into a fact. Skip greetings, questions and compliments. Return JSON only.\n"
    "Example. Speaker: Sam. Message: I adopted a beagle named Rex last spring, and I'm thinking about "
    "becoming a vet!\n"
    '{"claims": [{"subject": "Sam", "predicate": "adopted", "value": "a beagle named Rex last spring", '
    '"evidence": "I adopted a beagle named Rex last spring", "confidence": 0.95}, '
    '{"subject": "Sam", "predicate": "is thinking about becoming", "value": "a vet", '
    '"evidence": "I\'m thinking about becoming a vet", "confidence": 0.9}]}'
)

_PRED_SYNONYMS = {
    "live in": "lives_in", "lives in": "lives_in", "living in": "lives_in", "resides in": "lives_in",
    "work as": "works_as", "works as": "works_as", "is a": "is_a", "job": "works_as",
    "like": "likes", "likes": "likes", "love": "likes", "loves": "likes", "enjoys": "likes",
    "prefer": "prefers", "prefers": "prefers",
}


@dataclass
class Claim:
    subject: str
    predicate: str
    value: str
    evidence: str
    confidence: float
    start: int
    end: int
    key: str = ""
    review: bool = False
    extra: dict = field(default_factory=dict)

    def text(self) -> str:
        return f"{self.subject} {self.predicate} {self.value}".strip()


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"[^\w\s:-]", "", s).strip()


def canonical_key(subject: str, predicate: str, scope: str = "") -> str:
    p = _norm(predicate)
    p = _PRED_SYNONYMS.get(p, p.replace(" ", "_"))
    return f"{_norm(subject)}|{p}|{_norm(scope)}"


def ground(text: str, evidence: str) -> Optional[tuple[int, int]]:
    """Return offsets of the evidence span in text (exact, then case-insensitive)."""
    if not evidence:
        return None
    i = text.find(evidence)
    if i >= 0:
        return i, i + len(evidence)
    i = text.lower().find(evidence.lower())
    if i >= 0:
        return i, i + len(evidence)
    return None


def parse_claims(raw: str, text: str, speaker: str = "", scope: str = "",
                 min_conf: float = 0.5) -> list[Claim]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out: list[Claim] = []
    seen = set()
    for c in data.get("claims", []) if isinstance(data, dict) else []:
        try:
            subj = str(c.get("subject", "")).strip()
            pred = str(c.get("predicate", "")).strip()
            val = str(c.get("value", "")).strip()
            ev = str(c.get("evidence", "")).strip()
            conf = float(c.get("confidence", 0.0))
        except (TypeError, ValueError, AttributeError):
            continue
        if not (subj and pred and val):
            continue
        if subj.lower() in ("i", "me", "my", "myself", "user", "speaker") and speaker:
            subj = speaker
        span = ground(text, ev)
        if span is None:                 # ungrounded -> never a user fact
            continue
        key = canonical_key(subj, pred, scope)
        dedup = (key, _norm(val))
        if dedup in seen:
            continue
        seen.add(dedup)
        out.append(Claim(subj, pred, val, text[span[0]:span[1]], max(0.0, min(1.0, conf)),
                         span[0], span[1], key=key, review=conf < min_conf))
    return out


class ClaimExtractor:
    def __init__(self, llm: OllamaGateway):
        self.llm = llm

    def messages(self, text: str, speaker: str = "") -> list[dict]:
        who = f"Speaker: {speaker}\n" if speaker else ""
        return [{"role": "system", "content": EXTRACT_PROMPT},
                {"role": "user", "content": f"{who}Message: {text}"}]

    def extract(self, text: str, speaker: str = "", scope: str = "") -> list[Claim]:
        raw = self.llm.generate(self.messages(text, speaker), fmt=CLAIM_SCHEMA, num_predict=512)
        return parse_claims(raw, text, speaker=speaker, scope=scope)

    async def aextract(self, text: str, speaker: str = "", scope: str = "") -> list[Claim]:
        raw = await self.llm.agenerate(self.messages(text, speaker), fmt=CLAIM_SCHEMA, num_predict=512)
        return parse_claims(raw, text, speaker=speaker, scope=scope)


__all__ = ["Claim", "ClaimExtractor", "canonical_key", "parse_claims", "ground", "LLMUnavailable"]
