"""SQLite authority for CLEAR.

Connections run with foreign_keys=ON, WAL journaling, a busy timeout and
secure_delete=ON.  All mutations go through `Store.tx()` which issues
BEGIN IMMEDIATE and rolls back on any exception.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .config import ROOT

SCHEMA = (ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")

# Extra table used for alias (duplicate-expression) support.  Kept out of the
# minimal SRS schema file so that file stays identical to the specification
# core; created here at start-up.
EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS expressions (
    uid      TEXT NOT NULL,
    node_id  TEXT NOT NULL,
    group_id INTEGER NOT NULL,
    text     TEXT,
    vector   BLOB,
    dead     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (uid, node_id, group_id),
    FOREIGN KEY (uid, node_id) REFERENCES nodes(uid, id)
);
"""

ELIGIBLE = "ACTIVE"
SUPPORTING_STATES = ("ACTIVE", "EVICTED")          # parents that still lend support
DENIED_STATES = ("REVOKED", "INVALID")             # content must be purged


class StoreUnavailable(RuntimeError):
    pass


class Store:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False,
                                        timeout=30.0)
        except sqlite3.Error as e:  # pragma: no cover
            raise StoreUnavailable(str(e)) from e
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._in_tx = False
        c = self.conn
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        if path != ":memory:":
            c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA secure_delete=ON")
        c.execute("PRAGMA synchronous=NORMAL")
        c.executescript(SCHEMA)
        c.executescript(EXTRA_SCHEMA)

    # ------------------------------------------------------------------ tx
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._in_tx:              # nested use joins the outer transaction
                yield self.conn
                return
            try:
                self.conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as e:
                raise StoreUnavailable(str(e)) from e
            self._in_tx = True
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")
            finally:
                self._in_tx = False

    def read(self, sql: str, args: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(args)).fetchall()

    def read1(self, sql: str, args: Iterable = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(args)).fetchone()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            self.conn.close()

    # --------------------------------------------------------------- users
    def ensure_user(self, conn: sqlite3.Connection, uid: str) -> None:
        conn.execute("INSERT OR IGNORE INTO users(uid, epoch, max_seq) VALUES (?,0,-1)", (uid,))

    def epoch(self, uid: str) -> int:
        r = self.read1("SELECT epoch FROM users WHERE uid=?", (uid,))
        return int(r["epoch"]) if r else 0

    def bump_epoch(self, conn: sqlite3.Connection, uid: str) -> int:
        self.ensure_user(conn, uid)
        conn.execute("UPDATE users SET epoch=epoch+1 WHERE uid=?", (uid,))
        return int(conn.execute("SELECT epoch FROM users WHERE uid=?", (uid,)).fetchone()[0])

    # --------------------------------------------------------------- nodes
    def node(self, uid: str, nid: str) -> Optional[sqlite3.Row]:
        return self.read1("SELECT * FROM nodes WHERE uid=? AND id=?", (uid, nid))

    def states(self, uid: str, ids: Iterable[str]) -> dict[str, str]:
        ids = list(ids)
        out: dict[str, str] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = "SELECT id, state FROM nodes WHERE uid=? AND id IN (%s)" % ",".join("?" * len(chunk))
            for r in self.read(q, [uid, *chunk]):
                out[r["id"]] = r["state"]
        return out

    def active_bytes(self, uid: str, metadata_bytes: int = 0) -> int:
        r = self.read1("SELECT COALESCE(SUM(nbytes),0) AS b, COUNT(*) AS n FROM nodes "
                       "WHERE uid=? AND state='ACTIVE'", (uid,))
        return int(r["b"]) + metadata_bytes * int(r["n"])

    def physical_bytes(self) -> int:
        if self.path == ":memory:":
            r = self.read1("PRAGMA page_count")
            s = self.read1("PRAGMA page_size")
            return int(r[0]) * int(s[0])
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(self.path + suffix)
            if p.exists():
                total += p.stat().st_size
        return total


def now() -> float:
    return time.time()
