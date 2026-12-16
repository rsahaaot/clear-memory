"""Configuration for CLEAR.

Settings come from a JSON file (configs/base.json by default) and may be
overridden by environment variables prefixed with CLEAR_.  Every run of the
evaluation harness stores the resolved configuration in its manifest.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    # storage
    db_path: str = str(ROOT / "data" / "clear.db")
    journal_path: str = ""          # revocation journal; default <db>.journal
    journal_enabled: bool = True    # False only for the restore-without-journal ablation
    # models
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384
    llm_backend: str = "ollama"     # ollama | none
    llm_model: str = "qwen2.5:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_timeout: float = 300.0
    llm_num_predict: int = 96
    llm_seed: int = 0
    # retrieval (SRS section 5)
    pool: int = 50
    top_k: int = 8
    max_top_k: int = 32
    evidence_token_limit: int = 2048
    w_cos: float = 0.70
    w_rec: float = 0.20
    w_imp: float = 0.10
    retrievable_kinds: tuple = ("source", "fact", "summary")
    historical_retrieval: bool = False
    track_access: bool = True
    # utility / budget (SRS section 5)
    tau_days: float = 30.0
    F: float = 20.0
    D: float = 10.0
    w_r: float = 0.25
    w_f: float = 0.20
    w_s: float = 0.35
    w_d: float = 0.20
    w_n: float = 0.15
    budget_bytes: int = 0           # 0 = unlimited
    metadata_bytes: int = 96        # non-reclaimable row overhead counted in budget
    # behaviour switches (baselines / ablations)
    provenance: bool = True         # False -> only explicit targets are revoked (vector-only deletion)
    alt_support: bool = True        # False -> any denied parent kills a child (unconditional)
    atomic_content: bool = True     # clear/re-point content inside the revocation transaction
    expr_propagation: bool = True   # propagate changes of served expressions to children
    expr_guard: bool = True         # retrieval rejects nodes whose served expression is dead
    rebuild_summaries: bool = True
    epoch_fence: bool = True
    replay_registry: bool = True    # False -> hard delete rows, replay is re-accepted
    cache_enabled: bool = True
    reconsent_policy: str = "allow_new_events"  # or block_claim_key
    alias_threshold: float = 0.0    # >0 merges near-duplicate facts as alternative support
    # security
    hmac_key: str = ""              # set via CLEAR_HMAC_KEY; generated per DB otherwise
    tokens: dict = field(default_factory=dict)   # token -> uid
    admin_tokens: list = field(default_factory=list)
    confirm_ttl_s: float = 600.0
    resolve_min_sim: float = 0.30   # text selector: candidate threshold (cosine)
    resolve_margin: float = 0.15    # unambiguous only if top-1 beats top-2 by this margin
    # failure injection for tests only
    fail_cleanup: bool = False

    def resolved_journal(self) -> str:
        return self.journal_path or (self.db_path + ".journal")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tokens"] = {"<redacted>": len(self.tokens)}
        d["admin_tokens"] = len(self.admin_tokens)
        d["hmac_key"] = "<redacted>" if self.hmac_key else ""
        return d


def _coerce(cur: Any, raw: str) -> Any:
    if isinstance(cur, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(cur, int):
        return int(raw)
    if isinstance(cur, float):
        return float(raw)
    if isinstance(cur, (dict, list, tuple)):
        v = json.loads(raw)
        return tuple(v) if isinstance(cur, tuple) else v
    return raw


def load_settings(path: str | None = None, **overrides: Any) -> Settings:
    s = Settings()
    path = path or os.environ.get("CLEAR_CONFIG")
    if not path:
        local = ROOT / "configs" / "local.json"
        path = str(local if local.exists() else ROOT / "configs" / "base.json")
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in data.items():
            if hasattr(s, k):
                cur = getattr(s, k)
                setattr(s, k, tuple(v) if isinstance(cur, tuple) else v)
    for f in fields(s):
        env = os.environ.get("CLEAR_" + f.name.upper())
        if env is not None:
            setattr(s, f.name, _coerce(getattr(s, f.name), env))
    # CLEAR_TOKENS="tokenA:alice,tokenB:bob" is the simple way to configure users
    raw = os.environ.get("CLEAR_TOKENS_CSV")
    if raw:
        for pair in raw.split(","):
            if ":" in pair:
                t, u = pair.split(":", 1)
                s.tokens[t.strip()] = u.strip()
    for k, v in overrides.items():
        if not hasattr(s, k):
            raise KeyError(f"unknown setting {k}")
        setattr(s, k, v)
    return s
