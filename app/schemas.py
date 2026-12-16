"""Pydantic request/response contracts (SRS section 11)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ClaimIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    key: Optional[str] = Field(default=None, max_length=300)
    value: Optional[str] = Field(default=None, max_length=1000)
    subject: Optional[str] = Field(default=None, max_length=200)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)


class EventIn(BaseModel):
    event_id: Optional[str] = Field(default=None, max_length=128)
    seq: Optional[int] = Field(default=None, ge=0)
    text: str = Field(min_length=1, max_length=20000)
    speaker: str = Field(default="", max_length=200)
    scope: Optional[str] = Field(default=None, max_length=200)
    claims: list[ClaimIn] = Field(default_factory=list, max_length=100)
    extract: bool = False
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    reauthorize: bool = False


class EventOut(BaseModel):
    event_id: str
    source_id: Optional[str]
    claim_ids: list[str]
    epoch: int
    status: str
    blocked_claims: int = 0


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=32)
    generate: bool = True


class EvidenceOut(BaseModel):
    id: str
    kind: str
    score: float
    text: str


class QueryOut(BaseModel):
    answer: Optional[str]
    evidence_ids: list[str]
    epoch: int
    retries: int = 0
    cached: bool = False
    evidence: list[EvidenceOut] = Field(default_factory=list)


class ResolveIn(BaseModel):
    scope_type: Literal["event", "scope", "node", "claim", "text"]
    selector: Any

    @field_validator("selector")
    @classmethod
    def _sel(cls, v):
        if isinstance(v, list):
            if not v or len(v) > 1000 or not all(isinstance(x, (str, int)) for x in v):
                raise ValueError("selector list must hold 1..1000 strings")
            return [str(x) for x in v]
        if isinstance(v, (str, int)) and str(v).strip():
            return str(v)
        raise ValueError("selector must be a non-empty string or list of strings")


class ResolveOut(BaseModel):
    scope_type: str
    operation: Optional[str] = None
    targets: list[str]
    ambiguous: bool
    candidates: list[dict] = Field(default_factory=list)
    epoch: int
    confirmation_token: Optional[str]
    closure_counts: dict = Field(default_factory=dict)
    message: Optional[str] = None


class ForgetIn(BaseModel):
    operation_id: str = Field(min_length=1, max_length=128)
    confirmation_token: str = Field(min_length=10, max_length=200000)


class ForgetOut(BaseModel):
    operation_id: str
    epoch: int
    logical_status: str
    purge_status: str
    n_targets: int = 0
    n_closure: int = 0


class CompactIn(BaseModel):
    budget_bytes: int = Field(gt=0)
    policy: Literal["utility", "decay", "fifo", "lru"] = "utility"
    uid: Optional[str] = Field(default=None, max_length=200)
