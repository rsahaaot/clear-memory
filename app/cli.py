"""Command-line interface for CLEAR.

    python -m app.cli init --user alice            create a local config with an API token
    python -m app.cli doctor                       check Ollama, model, embeddings and database
    python -m app.cli serve                        start the API + web console on 127.0.0.1:8000
    python -m app.cli add   --user alice "I moved to Lyon last month."
    python -m app.cli ask   --user alice "Where do I live?"
    python -m app.cli forget --user alice --scope-type text --selector "where I live"
    python -m app.cli demo-locomo --user demo      load one public LoCoMo conversation
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import uuid
from pathlib import Path

from .config import ROOT, load_settings

LOCAL = ROOT / "configs" / "local.json"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def _settings():
    return load_settings()


def cmd_init(a) -> int:
    base = json.loads((ROOT / "configs" / "base.json").read_text(encoding="utf-8"))
    cfg = json.loads(LOCAL.read_text(encoding="utf-8")) if LOCAL.exists() else dict(base)
    cfg.setdefault("tokens", {})
    cfg.setdefault("admin_tokens", [])
    for t, u in list(cfg["tokens"].items()):
        if u == a.user:
            print(f"user '{a.user}' already has a token: {t}")
            return 0
    tok = "cl_" + secrets.token_urlsafe(24)
    cfg["tokens"][tok] = a.user
    if a.admin:
        cfg["admin_tokens"].append(tok)
    cfg.setdefault("db_path", str(ROOT / "data" / "clear.db"))
    LOCAL.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Created token for user '{a.user}'{' (admin)' if a.admin else ''}:\n  {tok}\n"
          f"Saved in {LOCAL}. Keep this file private.")
    return 0


def _memory(no_llm: bool = False):
    from .controller import ClearMemory
    s = _settings()
    if no_llm:
        s.llm_backend = "none"
    return ClearMemory(s)


def cmd_doctor(a) -> int:
    s = _settings()
    ok = True
    print(f"config            : {LOCAL if LOCAL.exists() else ROOT / 'configs' / 'base.json'}")
    print(f"database          : {s.db_path}")
    try:
        from .embed import Embedder
        v = Embedder(s.embed_model, s.embed_dim).encode(["hello"])
        print(f"embedding model   : OK ({s.embed_model}, dim={v.shape[1]})")
    except Exception as e:
        ok = False
        print(f"embedding model   : FAILED ({e})")
    from .llm import OllamaGateway
    g = OllamaGateway(s.ollama_url, s.llm_model)
    if g.available():
        d = g.digest()
        print(f"ollama            : OK at {s.ollama_url}")
        print(f"llm model         : {'OK ' + s.llm_model + ' digest=' + d[:12] if d else 'MISSING - run: ollama pull ' + s.llm_model}")
        ok = ok and bool(d)
    else:
        ok = False
        print(f"ollama            : NOT REACHABLE at {s.ollama_url} (install from https://ollama.com/download)")
    print(f"users configured  : {len(s.tokens)}")
    print("status            :", "ready" if ok else "needs attention")
    return 0 if ok else 1


def cmd_serve(a) -> int:
    import uvicorn
    print(f"CLEAR console: http://{a.host}:{a.port}/   API docs: http://{a.host}:{a.port}/docs")
    uvicorn.run("app.main:app", host=a.host, port=a.port, workers=1, log_level="info")
    return 0


def cmd_add(a) -> int:
    m = _memory(no_llm=not a.extract)
    r = m.add_event(a.user, a.event_id, None, a.text, speaker=a.speaker, scope=a.scope, extract=a.extract)
    print(json.dumps(r, indent=2))
    return 0


def cmd_ask(a) -> int:
    m = _memory(no_llm=a.no_llm)
    r = m.query(a.user, a.question, a.top_k, generate=not a.no_llm)
    if r.answer is not None:
        print("Answer:", r.answer)
    print("Evidence:")
    for h in r.hits:
        print(f"  [{h.kind:7s}] {h.score:.3f}  {h.text[:120]}")
    return 0


def cmd_forget(a) -> int:
    m = _memory(no_llm=True)
    sel = a.selector if len(a.selector) > 1 else a.selector[0]
    r = m.resolve(a.user, a.scope_type, sel)
    if r["ambiguous"]:
        print("Several memories match. Re-run with --scope-type node --selector <id>:")
        for c in r["candidates"]:
            print(f"  {c['id']}  [{c['kind']}] sim={c['similarity']}  {c['preview']}")
        return 2
    print(f"Operation {r['operation']} on {len(r['targets'])} target(s); closure preview: {r['closure_counts']}")
    if not a.yes:
        ans = input("Confirm forget? [y/N] ").strip().lower()
        if ans != "y":
            print("cancelled")
            return 1
    res = m.forget(a.user, a.operation_id or str(uuid.uuid4()), r["confirmation_token"])
    res.pop("closure_ids", None)
    print(json.dumps(res, indent=2))
    return 0


def cmd_status(a) -> int:
    m = _memory(no_llm=True)
    print(json.dumps(m.stats(a.user), indent=2))
    return 0


def cmd_demo(a) -> int:
    """Load one LoCoMo conversation (public benchmark) as a demo memory."""
    import datetime as dt
    import httpx
    cache = ROOT / "data" / "locomo10.json"
    if not cache.exists():
        print("downloading LoCoMo from", LOCOMO_URL)
        r = httpx.get(LOCOMO_URL, timeout=120, follow_redirects=True)
        r.raise_for_status()
        cache.write_bytes(r.content)
    data = json.loads(cache.read_text(encoding="utf-8"))
    conv = data[a.index]
    m = _memory(no_llm=True)
    c = conv["conversation"]
    seq = m.store.read1("SELECT max_seq FROM users WHERE uid=?", (a.user,))
    seq = int(seq[0]) + 1 if seq else 0
    n = 0
    k = 1
    while f"session_{k}" in c and (a.sessions <= 0 or k <= a.sessions):
        when = dt.datetime.strptime(c[f"session_{k}_date_time"], "%I:%M %p on %d %B, %Y").timestamp()
        for t in c[f"session_{k}"]:
            text = t["text"] + (f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else "")
            try:
                m.add_event(a.user, f"{conv['sample_id']}:{t['dia_id']}", seq, text, speaker=t["speaker"],
                            scope=f"session_{k}", created=when)
                seq += 1
                n += 1
            except Exception as e:
                print("skip", t["dia_id"], e)
        k += 1
    print(f"loaded {n} turns from {conv['sample_id']} into user '{a.user}'")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="clear", description="CLEAR command line")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("init"); p.add_argument("--user", required=True); p.add_argument("--admin", action="store_true"); p.set_defaults(f=cmd_init)
    p = sp.add_parser("doctor"); p.set_defaults(f=cmd_doctor)
    p = sp.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000); p.set_defaults(f=cmd_serve)
    p = sp.add_parser("add"); p.add_argument("--user", required=True); p.add_argument("text")
    p.add_argument("--speaker", default=""); p.add_argument("--scope"); p.add_argument("--event-id")
    p.add_argument("--extract", action="store_true"); p.set_defaults(f=cmd_add)
    p = sp.add_parser("ask"); p.add_argument("--user", required=True); p.add_argument("question")
    p.add_argument("--top-k", type=int, default=8); p.add_argument("--no-llm", action="store_true"); p.set_defaults(f=cmd_ask)
    p = sp.add_parser("forget"); p.add_argument("--user", required=True)
    p.add_argument("--scope-type", required=True, choices=["event", "scope", "node", "claim", "text"])
    p.add_argument("--selector", required=True, nargs="+"); p.add_argument("--operation-id")
    p.add_argument("--yes", action="store_true"); p.set_defaults(f=cmd_forget)
    p = sp.add_parser("status"); p.add_argument("--user", required=True); p.set_defaults(f=cmd_status)
    p = sp.add_parser("demo-locomo"); p.add_argument("--user", default="demo"); p.add_argument("--index", type=int, default=0)
    p.add_argument("--sessions", type=int, default=0); p.set_defaults(f=cmd_demo)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except Exception as e:  # user-facing message, no stack trace
        status = getattr(e, "status", None)
        print(f"error{f' ({status})' if status else ''}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
