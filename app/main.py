"""FastAPI service for CLEAR.

Run (single worker, local only):
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
OpenAPI docs: http://127.0.0.1:8000/docs     Web console: http://127.0.0.1:8000/
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from .auth import Principal, principal
from .cleanup import CleanupWorker
from .config import ROOT, Settings, load_settings
from .controller import ClearError, ClearMemory
from .embed import EmbeddingUnavailable
from .schemas import (CompactIn, EventIn, EventOut, EvidenceOut, ForgetIn, ForgetOut, QueryIn,
                      QueryOut, ResolveIn, ResolveOut)
from .store import StoreUnavailable

# No payload logging: only ids, status codes and timings are ever logged.
logging.basicConfig(level=os.environ.get("CLEAR_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("clear.api")

STATIC = ROOT / "app" / "static"


def create_app(settings: Optional[Settings] = None, memory: Optional[ClearMemory] = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        m = memory or ClearMemory(settings)
        app.state.memory = m
        app.state.worker = CleanupWorker(m)
        app.state.worker.start()
        # restart safety: any purge left pending by a crash is retried
        for (uid,) in m.store.read("SELECT DISTINCT uid FROM operations WHERE purge_status!='COMPLETE'"):
            for (op,) in m.store.read("SELECT op_id FROM operations WHERE uid=? AND purge_status!='COMPLETE'", (uid,)):
                app.state.worker.submit(uid, op)
        yield
        app.state.worker.stop()
        if memory is None:
            m.close()

    app = FastAPI(title="CLEAR", version="1.0.0", lifespan=lifespan,
                  description="Provenance-aware selective forgetting for long-term LLM memory.")
    app.state.settings = settings

    @app.exception_handler(ClearError)
    async def _clear(_: Request, e: ClearError):
        return JSONResponse(status_code=e.status, content={"detail": str(e)})

    @app.exception_handler(StoreUnavailable)
    async def _store(_: Request, e: StoreUnavailable):
        return JSONResponse(status_code=503, content={"detail": "memory authority unavailable"})

    @app.exception_handler(EmbeddingUnavailable)
    async def _emb(_: Request, e: EmbeddingUnavailable):
        return JSONResponse(status_code=503, content={"detail": "embedding model unavailable"})

    def mem(request: Request) -> ClearMemory:
        return request.app.state.memory

    @app.get("/health")
    async def health(request: Request):
        m = mem(request)
        llm_ok = await run_in_threadpool(m.llm.available) if m.llm else False
        return {"status": "ok", "llm": llm_ok, "llm_model": settings.llm_model,
                "embed_model": settings.embed_model}

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/v1/events", response_model=EventOut)
    async def events(body: EventIn, request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        res = await run_in_threadpool(
            m.add_event, p.uid, body.event_id, body.seq, body.text, speaker=body.speaker, scope=body.scope,
            claims=[c.model_dump() for c in body.claims], extract=body.extract,
            importance=body.importance, reauthorize=body.reauthorize)
        log.info("event uid_hash=%s status=%s claims=%d", m.token(p.uid)[:8], res["status"], len(res["claim_ids"]))
        return res

    @app.post("/v1/query", response_model=QueryOut)
    async def query(body: QueryIn, request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        r = await m.aquery(p.uid, body.query, body.top_k, generate=body.generate)
        ev = [EvidenceOut(id=h.id, kind=h.kind, score=round(h.score, 4), text=h.text) for h in r.hits]
        return QueryOut(answer=r.answer, evidence_ids=r.evidence_ids, epoch=r.epoch, retries=r.retries,
                        cached=r.cached, evidence=ev)

    @app.post("/v1/forget/resolve", response_model=ResolveOut)
    async def resolve(body: ResolveIn, request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        return await run_in_threadpool(m.resolve, p.uid, body.scope_type, body.selector)

    @app.post("/v1/forget", response_model=ForgetOut)
    async def forget(body: ForgetIn, request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        res = await run_in_threadpool(m.forget, p.uid, body.operation_id, body.confirmation_token, False)
        if res.get("purge_status") != "COMPLETE":
            request.app.state.worker.submit(p.uid, body.operation_id)
        return res

    @app.get("/v1/operations/{op_id}")
    async def operation(op_id: str, request: Request, p: Principal = Depends(principal)):
        return mem(request).operation(p.uid, op_id)

    @app.post("/v1/operations/{op_id}/retry")
    async def retry(op_id: str, request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        m.operation(p.uid, op_id)
        return await run_in_threadpool(m.cleanup, p.uid, op_id)

    @app.post("/v1/memory/compact")
    async def compact(body: CompactIn, request: Request, p: Principal = Depends(principal)):
        if not p.admin:
            raise HTTPException(status_code=403, detail="admin only")
        m = mem(request)
        res = await run_in_threadpool(m.compact, body.uid or p.uid, body.budget_bytes, body.policy)
        res.pop("evicted_ids", None)
        return res

    @app.get("/v1/memory")
    async def list_memory(request: Request, state: Optional[str] = None, kind: Optional[str] = None,
                     limit: int = 200, offset: int = 0, p: Principal = Depends(principal)):
        limit = max(1, min(1000, limit))
        return mem(request).list_nodes(p.uid, state, kind, limit, max(0, offset))

    @app.get("/v1/stats")
    async def stats(request: Request, p: Principal = Depends(principal)):
        return mem(request).stats(p.uid)

    @app.get("/v1/operations")
    async def operations(request: Request, p: Principal = Depends(principal)):
        m = mem(request)
        rows = m.store.read("SELECT op_id FROM operations WHERE uid=? ORDER BY created DESC LIMIT 100", (p.uid,))
        return [m.operation(p.uid, r[0]) for r in rows]

    return app


app = create_app() if os.environ.get("CLEAR_NO_APP") != "1" else None
