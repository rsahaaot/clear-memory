"""Bearer-token authentication.  The uid always comes from the token, never the body."""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException, Request


@dataclass
class Principal:
    uid: str
    admin: bool


def _match(token: str, table: dict) -> Optional[str]:
    for t, uid in table.items():
        if hmac.compare_digest(t.encode(), token.encode()):
            return uid
    return None


def principal(request: Request, authorization: Optional[str] = Header(default=None)) -> Principal:
    s = request.app.state.settings
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    tok = authorization.split(" ", 1)[1].strip()
    uid = _match(tok, s.tokens)
    if uid is None:
        raise HTTPException(status_code=401, detail="invalid token")
    admin = any(hmac.compare_digest(tok.encode(), a.encode()) for a in s.admin_tokens)
    return Principal(uid=uid, admin=admin)
