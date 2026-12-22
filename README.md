# CLEAR

**Content-Level Erasure with Atomic Revocation: recomputation-free deletion propagation for LLM-derived memory.**

CLEAR is an external memory service for a frozen local LLM. It stores what a user tells an
assistant as typed memory nodes (raw turns, extracted facts, digests, summaries) linked by explicit
provenance. The derived nodes are views over the user's turns, and the view definition is an LLM call, so
recomputing a view after a delete is slow and does not reproduce the stored text. CLEAR therefore keeps one
*expression* (text and embedding) per alternative support group, the texts that deduplication would otherwise
discard, and pins every derivation to the parent expression it read. A forget runs as one transaction over
flags, counters, and pointers: it revokes the targets, clears the content of everything that lost its support,
switches surviving nodes to an expression that is still supported, and invalidates digests that read withdrawn
wording. No LLM call runs inside the commit, and withdrawn content is never served, not even before cleanup has
run or after it has failed. An epoch check discards answers generated while a forget committed, and revoked
content cannot come back through replayed events, restarts, response caches, or a restored backup.

The memory controller, not the LLM, decides what is eligible. The LLM only reads re-checked evidence.

---

## 1. Install (Windows, macOS or Linux)

Requirements: Python 3.10 or newer (3.11 recommended), about 4 GB free disk, 8 GB RAM or more.

```powershell
# Windows PowerShell, inside the clear-memory folder
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install **Ollama** from <https://ollama.com/download>, start it, then pull the model used in the paper:

```bash
ollama pull qwen2.5:3b
```

The embedding model (`sentence-transformers/all-MiniLM-L6-v2`, 384-d) downloads automatically on first use.

## 2. First run

```bash
python -m app.cli init --user alice --admin     # prints an API token and writes configs/local.json
python -m app.cli doctor                        # checks Ollama, the model, embeddings and the database
python -m app.cli serve                         # http://127.0.0.1:8000  (web console)  /docs (API)
```

Open <http://127.0.0.1:8000>, paste the token and press **Connect**.

The web console has four parts:

| Panel | What it does |
|---|---|
| **Ask your memory** | Retrieves verified evidence and (optionally) generates an answer with the local LLM. Shows every evidence record with its score. |
| **Add a memory** | Stores a user message. Tick *extract facts* to have the LLM pull grounded claims out of it. |
| **Forget** | Resolve what to forget (by matching text, node id, event id, whole session/scope, or claim key), preview how many sources, facts and summaries will be denied, then confirm. Ambiguous text matches ask you to pick one. |
| **Memory / Operations audit** | Browse nodes by state; revoked rows never show content. The audit lists every operation with its epoch, logical status and purge status. |

### Try it on real data

```bash
python -m app.cli init --user demo
python -m app.cli demo-locomo --user demo --sessions 3     # loads 3 sessions of the public LoCoMo benchmark
python -m app.cli ask --user demo "When did Caroline go to the LGBTQ support group?"
python -m app.cli forget --user demo --scope-type scope --selector session_1
python -m app.cli ask --user demo "When did Caroline go to the LGBTQ support group?"
```

## 3. Command line

```
python -m app.cli add    --user alice "I moved to Lyon last month." [--extract] [--scope trip-2026]
python -m app.cli ask    --user alice "Where do I live?" [--no-llm]
python -m app.cli forget --user alice --scope-type text  --selector "where I live"
python -m app.cli forget --user alice --scope-type event --selector <event-id> --yes
python -m app.cli status --user alice
```

## 4. HTTP API

All endpoints need `Authorization: Bearer <token>`. The user id always comes from the token.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /v1/events` | `event_id?, seq?, text, speaker?, scope?, claims?[], extract?` | `event_id, source_id, claim_ids, epoch, status`; **409** stale sequence or replay of a revoked event |
| `POST /v1/query` | `query, top_k (1-32), generate?` | `answer, evidence_ids, evidence[], epoch`; **409** after a repeated fence failure; **503** if the LLM is down |
| `POST /v1/forget/resolve` | `scope_type (event, scope, node, claim, text), selector` | target ids, closure preview, `confirmation_token` bound to the current epoch (no mutation) |
| `POST /v1/forget` | `operation_id, confirmation_token` | `epoch, logical_status, purge_status`; **409** stale token |
| `GET /v1/operations/{id}` | | logical/cleanup status, counts, timestamps (never content) |
| `POST /v1/memory/compact` | `budget_bytes, policy (utility, decay, fifo, lru)` | admin only; eviction counts and active bytes |
| `GET /v1/memory`, `GET /v1/stats`, `GET /v1/operations` | | browse nodes (no content for denied rows), counts, audit |

Errors: 401/403 authentication, 422 malformed input, 409 conflicts, 503 when the store, embedder or LLM is unavailable (the service fails closed).

## 5. Forgetting mechanism

* **Provenance.** Every derived node records support sets in disjunctive normal form: it survives while at least
  one set has all parents eligible. Revoking a source invalidates exactly the descendants that lose all support.
* **Operations.** `FORGET_SOURCE` revokes turns and their unsupported derivatives. `FORGET_CLAIM` revokes every
  version of a claim and the source fragments that state it. Updates (same claim key, new value) *supersede* the old
  version. Budget *eviction* drops low-utility content without creating a consent prohibition.
* **Epoch fence.** Each revocation increments the user's epoch in the same transaction. A query captures the epoch,
  generates into a buffer, then re-checks epoch and evidence states under the per-user lock before publishing;
  otherwise it retries once with fresh evidence. Cache keys include the epoch.
* **Resurrection controls.** Revoked event ids and stale sequence numbers are rejected. An append-only journal of
  opaque ids is replayed at start-up, so restoring an old backup cannot revive revoked content.
* **Cleanup.** Payloads, vectors, duplicate expressions and cached answers are purged in the background; mixed
  summaries are rebuilt from surviving facts. A job is marked complete only after verification.

What CLEAR does **not** claim: removal from model weights, erasure from storage media, SQLite WAL pages
before checkpoint, OS-level backups or provider logs, or prevention of the model inferring a fact on its own.

## 6. Configuration

`configs/base.json` holds the defaults from the specification (pool 50, top-k 8, 2,048 evidence tokens,
retrieval weights 0.70/0.20/0.10, utility weights 0.25/0.20/0.35/0.20/0.15, tau = 30 days, F = 20, D = 10).
`configs/local.json` (created by `init`, git-ignored) overrides them and stores tokens. Any setting can also be
set with an environment variable `CLEAR_<NAME>`, e.g. `CLEAR_LLM_MODEL=qwen2.5:7b`.

## 7. Tests

```bash
python -m pytest -q
```

The suite covers the acceptance matrix T01-T09 of the specification, property tests that compare incremental
invalidation with a full recomputation on random DAGs (Hypothesis), fault injection before commit, cleanup
failure and retry, tenant isolation, API contracts, physical absence of purged text from the database file, and
(when Ollama is running) real-model extraction and answer/abstention tests.

## 8. Reproducing the paper

All datasets are public. Download them into `data/` (or point the environment variables at them):

```bash
bash scripts/download_data.sh          # LoCoMo, LongMemEval-S, MEME, Bemula, Tensor Trust
ollama pull qwen2.5:3b && ollama pull qwen2.5:1.5b && ollama pull qwen2.5:0.5b && ollama pull llama3.2:3b
```

| Question | Command |
|---|---|
| RQ1 comparison with database methods (cascade, counting, semiring, DRed, unpinned, CLEAR) | `python -m eval.run_db_baselines` and `python -m eval.run_dred_scale` |
| RQ2 provenance quality | `python -m eval.provenance_auto && bash eval/run_prov_sensitivity.sh` |
| RQ3 exposure before and after cleanup | `python -m eval.run_revocation --out e1pend_dp --variants B4 A2 D P --turn-events 10 --retained 20 --digests --pending --alias 0.85` |
| RQ4 MEME and Bemula | `python -m eval.run_forget_bench meme --gen-systems TD P --agg-systems P TD --k-res 12` and `python -m eval.run_forget_bench bemula --gen-systems TD P "P*"`; model sizes with `--answer-model qwen2.5:1.5b` |
| judge validation | `python -m eval.run_judge --step 1` |
| RQ5 merge validation | `python -m eval.run_merge_validation` |
| RQ6 adversarial | `python -m eval.run_injection --n 100`, `python -m eval.run_paraphrase_probes`, `pytest tests/test_tenant_fuzz.py` |
| RQ6 crashes and concurrency | `python -m eval.run_crash --trials 120`, `python -m eval.run_robustness --out e3race --parts b --trials 30` |
| RQ7 cost and scale | `python -m eval.run_closure_scale`, `python -m eval.run_load`, `python -m eval.run_compact_timing` |
| byte-budget retention (not in the paper) | `python -m eval.run_budget`, `python -m eval.tune_budget` |
| all tables and graphs | `python -m eval.report` then `python -m eval.plots_paper` (writes into `paper/`) |

The raw outputs used in the paper (probe-level and item-level JSONL, LLM response caches keyed by prompt hash,
manifests) are in `results/`; large JSONL files are gzip-compressed. Every run writes a `manifest.json` with
seeds, configuration, library releases, dataset SHA-256 and model digest.

The manuscript source is one LaTeX file, `paper/CLEAR_manuscript.tex` (Springer `svjour3` template, figures as PNG in `paper/figs/`); tables come from `eval/report.py` and `runs/dbbase/`, graphs from `eval/plots_paper.py`.

## 9. Layout

```
app/        main (FastAPI), controller, store, provenance, retrieve, policy, llm, extract, cleanup, auth, schemas, cli
app/static/ web console
sql/        schema.sql
configs/    base.json, ablations.json
tests/      pytest suite
eval/       adapters, experiment runners, report and graph builders
scripts/    data download
paper/      manuscript source
results/    raw experiment outputs
```

## License and data

Code: MIT. LoCoMo, LongMemEval, MEME, Bemula, PAWS and Tensor Trust are used under their own licenses and are not redistributed here.
