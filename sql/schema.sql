-- CLEAR relational authority (SQLite 3).
-- Every table is scoped by uid; composite keys and foreign keys keep tenants apart.
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
    uid   TEXT PRIMARY KEY,
    epoch INTEGER NOT NULL DEFAULT 0,
    max_seq INTEGER NOT NULL DEFAULT -1
);

-- kind: source | fact | summary
-- state: ACTIVE | SUPERSEDED | REVOKED | EVICTED | INVALID
CREATE TABLE IF NOT EXISTS nodes (
    uid        TEXT NOT NULL,
    id         TEXT NOT NULL,
    claim_key  TEXT,
    version    INTEGER NOT NULL DEFAULT 1,
    kind       TEXT NOT NULL CHECK (kind IN ('source','fact','summary')),
    state      TEXT NOT NULL CHECK (state IN ('ACTIVE','SUPERSEDED','REVOKED','EVICTED','INVALID')),
    payload    TEXT,
    vector     BLOB,
    nbytes     INTEGER NOT NULL DEFAULT 0,
    created    REAL NOT NULL,
    accessed   REAL,
    hits       INTEGER NOT NULL DEFAULT 0,
    importance REAL NOT NULL DEFAULT 0.5,
    pinned     INTEGER NOT NULL DEFAULT 0,
    event_seq  INTEGER,
    event_id   TEXT,
    scope      TEXT,
    subject    TEXT,
    expr_group INTEGER,            -- support group whose expression is served (derived nodes)
    replaced_by TEXT,              -- successor of a rebuilt summary
    topo       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (uid, id),
    FOREIGN KEY (uid) REFERENCES users(uid)
);
CREATE INDEX IF NOT EXISTS active_idx ON nodes(uid, state, claim_key);
CREATE INDEX IF NOT EXISTS kind_idx   ON nodes(uid, kind, state);
CREATE INDEX IF NOT EXISTS scope_idx  ON nodes(uid, scope);
CREATE INDEX IF NOT EXISTS event_idx  ON nodes(uid, event_id);

-- Disjunctive normal form: child is supported if ANY group has ALL parents eligible.
CREATE TABLE IF NOT EXISTS supports (
    uid      TEXT NOT NULL,
    child    TEXT NOT NULL,
    group_id INTEGER NOT NULL,
    parent   TEXT NOT NULL,
    parent_expr INTEGER,                    -- expression of a derived parent consumed by this group
    PRIMARY KEY (uid, child, group_id, parent),
    FOREIGN KEY (uid, child)  REFERENCES nodes(uid, id),
    FOREIGN KEY (uid, parent) REFERENCES nodes(uid, id)
);
CREATE INDEX IF NOT EXISTS parent_idx ON supports(uid, parent);

-- Event registry: survives revocation (opaque ids only) and blocks replay.
CREATE TABLE IF NOT EXISTS events (
    uid      TEXT NOT NULL,
    event_id TEXT NOT NULL,
    seq      INTEGER NOT NULL,
    status   TEXT NOT NULL DEFAULT 'ACTIVE',
    received REAL NOT NULL,
    PRIMARY KEY (uid, event_id),
    UNIQUE (uid, seq),
    FOREIGN KEY (uid) REFERENCES users(uid)
);

-- Scoped revocation rules. scope_token is a keyed HMAC, never plaintext.
CREATE TABLE IF NOT EXISTS revocations (
    uid         TEXT NOT NULL,
    op_id       TEXT NOT NULL,
    scope_token TEXT NOT NULL,
    epoch       INTEGER NOT NULL,
    cutoff_seq  INTEGER NOT NULL,
    status      TEXT NOT NULL,
    PRIMARY KEY (uid, op_id, scope_token)
);

-- Content-free operation audit.
CREATE TABLE IF NOT EXISTS operations (
    uid            TEXT NOT NULL,
    op_id          TEXT NOT NULL,
    op_type        TEXT NOT NULL,
    epoch          INTEGER NOT NULL,
    logical_status TEXT NOT NULL,
    purge_status   TEXT NOT NULL,
    n_targets      INTEGER NOT NULL DEFAULT 0,
    n_closure      INTEGER NOT NULL DEFAULT 0,
    n_rebuilt      INTEGER NOT NULL DEFAULT 0,
    created        REAL NOT NULL,
    committed      REAL,
    purged         REAL,
    detail         TEXT,
    PRIMARY KEY (uid, op_id)
);

-- Physical cleanup jobs, one per affected node.
CREATE TABLE IF NOT EXISTS jobs (
    uid     TEXT NOT NULL,
    op_id   TEXT NOT NULL,
    node_id TEXT NOT NULL,
    status  TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (uid, op_id, node_id)
);

-- Content-free eviction records (why a node was evicted).
CREATE TABLE IF NOT EXISTS evictions (
    uid      TEXT NOT NULL,
    node_id  TEXT NOT NULL,
    op_id    TEXT NOT NULL,
    utility  REAL NOT NULL,
    bytes    INTEGER NOT NULL,
    policy   TEXT NOT NULL,
    at       REAL NOT NULL,
    PRIMARY KEY (uid, node_id, op_id)
);

-- Response cache: key binds uid, epoch, query hash and model configuration.
CREATE TABLE IF NOT EXISTS cache (
    uid       TEXT NOT NULL,
    ckey      TEXT NOT NULL,
    epoch     INTEGER NOT NULL,
    answer    TEXT,
    evidence  TEXT,
    created   REAL NOT NULL,
    PRIMARY KEY (uid, ckey)
);
