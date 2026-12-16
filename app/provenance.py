"""Content-level provenance: AND/OR support sets over *expressions*.

Model
-----
Every derived node has one or more support groups; group g of node n carries
its own expression (text + vector), stored in ``expressions(n, g)``.  A
membership ``(child, g, parent, parent_expr)`` records that group g of the
child was produced from ``parent`` and, when the parent is itself derived,
from the specific expression ``parent_expr`` of that parent that was served
when the child was built.  Sources have no expressions (``parent_expr`` NULL).

* A membership is *alive* if the parent lends support (ACTIVE or EVICTED) and,
  when pinned, the pinned parent expression is not dead.
* A group is *alive* if all its memberships are alive and it has not been
  marked dead before.  Dead groups are persisted (``expressions.dead = 1``).
* A node is supported if some group is alive (alternative support) or, in the
  unconditional mode, if every group is alive.
* An ACTIVE node always serves the expression of an alive group
  (``nodes.expr_group``); its payload equals that expression's text.

The closure below runs inside the revocation transaction.  It denies the
targets, marks every group that loses a membership as dead, denies nodes left
without support, re-points survivors whose served expression died, and
propagates *both* denials and expression changes to children, so a summary
that consumed a withdrawn expression is invalidated even though the fact it
was built from survives.  Content is cleared in the same transaction
(``atomic=True``); only the physical steps (cache rows, summary rebuild, WAL
checkpoint) are left to the cleanup worker.

Two implementations are provided: ``closure`` (counter-based, each membership
inspected once per change of its parent plus one initial scan of every touched
child) and ``closure_reference`` (re-evaluates all groups of a child whenever
one parent changes).  They are checked against each other and against an
independent oracle by the property tests.
"""
from __future__ import annotations

import sqlite3
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

LENDING = ("ACTIVE", "EVICTED")
_LEND_SQL = "('ACTIVE','EVICTED')"


class ProvenanceError(ValueError):
    pass


# --------------------------------------------------------------------------- insert
def parent_info(conn: sqlite3.Connection, uid: str, parents: Iterable[str]) -> dict:
    parents = list(dict.fromkeys(parents))
    out: dict = {}
    for i in range(0, len(parents), 500):
        chunk = parents[i:i + 500]
        q = ("SELECT id, state, topo, expr_group FROM nodes WHERE uid=? AND id IN (%s)"
             % ",".join("?" * len(chunk)))
        for r in conn.execute(q, [uid, *chunk]):
            out[r[0]] = (r[1], int(r[2]), r[3])
    return out


def expression_alive(conn: sqlite3.Connection, uid: str, node: str, group: Optional[int]) -> bool:
    if group is None:
        return True
    r = conn.execute("SELECT dead, text FROM expressions WHERE uid=? AND node_id=? AND group_id=?",
                     (uid, node, int(group))).fetchone()
    return r is not None and int(r[0]) == 0 and r[1] is not None


def validate_groups(conn: sqlite3.Connection, uid: str, groups: Sequence[Sequence[str]]) -> int:
    """Check groups and return the topological level a child must take."""
    if not groups or any(len(g) == 0 for g in groups):
        raise ProvenanceError("support sets must be non-empty")
    flat = [p for g in groups for p in g]
    info = parent_info(conn, uid, flat)
    missing = [p for p in flat if p not in info]
    if missing:
        raise ProvenanceError(f"unknown parent ids for this user: {len(missing)} missing")
    if any(info[p][0] not in LENDING for p in flat):
        raise ProvenanceError("parents must be eligible (ACTIVE or EVICTED)")
    for p in flat:
        if info[p][0] == "ACTIVE" and not expression_alive(conn, uid, p, info[p][2]):
            raise ProvenanceError("a parent serves a withdrawn expression")
    return 1 + max(info[p][1] for p in flat)


def add_support(conn: sqlite3.Connection, uid: str, child: str, groups: Sequence[Sequence[str]],
                start_group: int = 0) -> list[int]:
    """Record support groups for ``child``; each derived parent is pinned to the
    expression it serves right now."""
    if not groups:
        raise ProvenanceError("support sets must be non-empty")
    row = conn.execute("SELECT topo FROM nodes WHERE uid=? AND id=?", (uid, child)).fetchone()
    if row is None:
        raise ProvenanceError("child does not exist")
    child_topo = int(row[0])
    info = parent_info(conn, uid, [p for g in groups for p in g])
    gids = []
    for k, g in enumerate(groups):
        g = list(dict.fromkeys(g))
        if not g:
            raise ProvenanceError("support sets must be non-empty")
        rows = []
        for p in g:
            if p == child:
                raise ProvenanceError("self-support creates a cycle")
            if p not in info:
                raise ProvenanceError("unknown parent")
            state, topo, pexpr = info[p]
            if topo >= child_topo:
                raise ProvenanceError("support edge violates topological order (cycle risk)")
            if state not in LENDING:
                raise ProvenanceError("parent not eligible")
            rows.append((uid, child, start_group + k, p, pexpr))
        conn.executemany("INSERT INTO supports(uid, child, group_id, parent, parent_expr) VALUES (?,?,?,?,?)", rows)
        gids.append(start_group + k)
    return gids


def next_group_id(conn: sqlite3.Connection, uid: str, child: str) -> int:
    r = conn.execute("SELECT COALESCE(MAX(group_id), -1) FROM supports WHERE uid=? AND child=?",
                     (uid, child)).fetchone()
    return int(r[0]) + 1


def children_of(conn: sqlite3.Connection, uid: str, parent: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT DISTINCT child FROM supports WHERE uid=? AND parent=?", (uid, parent))]


def parents_of(conn: sqlite3.Connection, uid: str, child: str) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for g, p in conn.execute("SELECT group_id, parent FROM supports WHERE uid=? AND child=? ORDER BY group_id",
                             (uid, child)):
        groups.setdefault(int(g), []).append(p)
    return groups


def alive_groups(conn: sqlite3.Connection, uid: str, child: str) -> list[int]:
    """Groups of ``child`` whose memberships are all alive and that are not dead."""
    out = []
    for g, mem in _memberships(conn, uid, child).items():
        if _group_dead_flag(conn, uid, child, g):
            continue
        if all(_membership_alive(conn, uid, p, pe) for p, pe in mem):
            out.append(g)
    return sorted(out)


def _memberships(conn, uid, child) -> dict[int, list]:
    out: dict[int, list] = {}
    for g, p, pe in conn.execute("SELECT group_id, parent, parent_expr FROM supports WHERE uid=? AND child=?",
                                 (uid, child)):
        out.setdefault(int(g), []).append((p, pe))
    return out


def _group_dead_flag(conn, uid, node, g) -> bool:
    r = conn.execute("SELECT dead FROM expressions WHERE uid=? AND node_id=? AND group_id=?", (uid, node, g)).fetchone()
    return bool(r is not None and int(r[0]) == 1)


def _membership_alive(conn, uid, parent, pexpr) -> bool:
    r = conn.execute("SELECT state FROM nodes WHERE uid=? AND id=?", (uid, parent)).fetchone()
    if r is None or r[0] not in LENDING:
        return False
    if pexpr is None:
        return True
    d = conn.execute("SELECT dead FROM expressions WHERE uid=? AND node_id=? AND group_id=?",
                     (uid, parent, int(pexpr))).fetchone()
    return d is not None and int(d[0]) == 0


def has_support(conn: sqlite3.Connection, uid: str, child: str, alt_support: bool = True) -> bool:
    mem = _memberships(conn, uid, child)
    if not mem:
        return True
    alive = alive_groups(conn, uid, child)
    return len(alive) > 0 if alt_support else len(alive) == len(mem)


# --------------------------------------------------------------------------- closure
@dataclass
class ClosureResult:
    changed: list = field(default_factory=list)          # targets + denied descendants, in order
    broken: list = field(default_factory=list)           # (survivor, dead group)
    repointed: list = field(default_factory=list)        # (survivor, new served group)
    memberships_scanned: int = 0
    queries: int = 0


def _deny_content(conn, uid, nid):
    conn.execute("UPDATE nodes SET payload=NULL, vector=NULL, nbytes=0 WHERE uid=? AND id=?", (uid, nid))
    conn.execute("UPDATE expressions SET text=NULL, vector=NULL, dead=1 WHERE uid=? AND node_id=?", (uid, nid))


def _kill_group(conn, uid, nid, g, atomic):
    if atomic:
        conn.execute("UPDATE expressions SET text=NULL, vector=NULL, dead=1 WHERE uid=? AND node_id=? AND group_id=?",
                     (uid, nid, g))
    else:   # deferred ablation: the withdrawn wording stays until cleanup
        conn.execute("UPDATE expressions SET dead=1 WHERE uid=? AND node_id=? AND group_id=?", (uid, nid, g))


def _repoint(conn, uid, nid, alive_sorted, res):
    cur = conn.execute("SELECT expr_group FROM nodes WHERE uid=? AND id=?", (uid, nid)).fetchone()
    if cur is None:
        return
    if cur[0] is not None and int(cur[0]) in alive_sorted:
        return
    for g in alive_sorted:
        e = conn.execute("SELECT text, vector FROM expressions WHERE uid=? AND node_id=? AND group_id=? "
                         "AND text IS NOT NULL AND dead=0", (uid, nid, g)).fetchone()
        if e is not None:
            text = e[0].split("\x1e")[0]
            nb = len(text.encode()) + (len(e[1]) if e[1] else 0)
            conn.execute("UPDATE nodes SET payload=?, vector=?, nbytes=?, expr_group=? WHERE uid=? AND id=?",
                         (text, e[1], nb, g, uid, nid))
            res.repointed.append((nid, g))
            return


def closure(conn: sqlite3.Connection, uid: str, targets: Sequence[str], *,
            target_state: str = "REVOKED", descend_state: str = "INVALID",
            alt_support: bool = True, provenance: bool = True,
            affected_states: Sequence[str] = ("ACTIVE", "EVICTED", "SUPERSEDED"),
            atomic: bool = True, expr_propagation: bool = True, deny_content: Optional[bool] = None
            ) -> ClosureResult:
    """Counter-based content-level closure (runs inside the caller's transaction).

    deny_content: clear payloads of denied nodes in this transaction (defaults to
    ``atomic`` for revocation; supersession keeps history so passes False).
    """
    deny_content = atomic if deny_content is None else deny_content
    res = ClosureResult()
    targets = list(dict.fromkeys(targets))
    denied = set(targets)
    res.changed = list(targets)
    conn.executemany("UPDATE nodes SET state=? WHERE uid=? AND id=?", [(target_state, uid, x) for x in targets])
    if deny_content:
        for t in targets:
            _deny_content(conn, uid, t)
    if not provenance:
        return res
    aff = set(affected_states)
    # per touched child: group -> [dead_flag, members_left_dead_count]; alive group count
    gdead: dict[str, dict[int, bool]] = {}
    pre_dead: dict[str, set] = {}
    dead_exprs: dict[str, set] = {t: {"*"} for t in targets}      # node -> dead groups ("*" = node denied)
    queue = deque(targets)

    def init_child(c):
        mem = _memberships(conn, uid, c)
        res.queries += 1
        st = {}
        for g, ms in mem.items():
            res.memberships_scanned += len(ms)
            dead = _group_dead_flag(conn, uid, c, g) or not all(_membership_alive(conn, uid, p, pe) for p, pe in ms)
            st[g] = dead
        gdead[c] = st
        pre_dead[c] = {g for g in mem if _group_dead_flag(conn, uid, c, g)}

    while queue:
        p = queue.popleft()
        pdead = dead_exprs.get(p, set())
        rows = conn.execute("SELECT child, group_id, parent_expr FROM supports WHERE uid=? AND parent=?",
                            (uid, p)).fetchall()
        res.queries += 1
        touched = []
        for c, g, pe in rows:
            res.memberships_scanned += 1
            if c in denied:
                continue
            r = conn.execute("SELECT state FROM nodes WHERE uid=? AND id=?", (uid, c)).fetchone()
            if r is None or r[0] not in aff:
                continue
            if c not in gdead:
                init_child(c)          # computes alive/dead of every group from current states
            dies = ("*" in pdead) or (pe is not None and int(pe) in pdead)
            if dies and not gdead[c].get(int(g), True):
                gdead[c][int(g)] = True
            if c not in touched:
                touched.append(c)
        for c in touched:
            st = gdead[c]
            alive = sorted(g for g, d in st.items() if not d)
            supported = (len(alive) > 0) if alt_support else (len(alive) == len(st))
            newly_dead = [g for g, d in st.items()
                          if d and g not in dead_exprs.get(c, set()) and g not in pre_dead.get(c, set())]
            if not supported:
                conn.execute("UPDATE nodes SET state=? WHERE uid=? AND id=?", (descend_state, uid, c))
                if deny_content:
                    _deny_content(conn, uid, c)
                denied.add(c)
                dead_exprs[c] = {"*"}
                res.changed.append(c)
                queue.append(c)
                continue
            if newly_dead:
                for g in newly_dead:
                    if not _group_dead_flag(conn, uid, c, g):
                        _kill_group(conn, uid, c, g, atomic)
                    res.broken.append((c, g))
                dead_exprs.setdefault(c, set()).update(newly_dead)
                if atomic:
                    _repoint(conn, uid, c, alive, res)
                if expr_propagation:
                    queue.append(c)    # children pinned to a dead expression must be re-evaluated
    return res


def closure_reference(conn, uid, targets, *, alt_support=True, atomic=True, target_state="REVOKED",
                      descend_state="INVALID", affected_states=("ACTIVE", "EVICTED", "SUPERSEDED")) -> ClosureResult:
    """Re-evaluation closure: every time a parent changes, all groups of each child are
    recomputed from the database.  Same semantics as ``closure``; kept for testing and for
    the complexity benchmark."""
    res = ClosureResult()
    targets = list(dict.fromkeys(targets))
    res.changed = list(targets)
    conn.executemany("UPDATE nodes SET state=? WHERE uid=? AND id=?", [(target_state, uid, x) for x in targets])
    for t in targets:
        if atomic:
            _deny_content(conn, uid, t)
    denied = set(targets)
    queue = deque(targets)
    while queue:
        p = queue.popleft()
        for c in children_of(conn, uid, p):
            res.queries += 1
            if c in denied:
                continue
            r = conn.execute("SELECT state FROM nodes WHERE uid=? AND id=?", (uid, c)).fetchone()
            if r is None or r[0] not in affected_states:
                continue
            mem = _memberships(conn, uid, c)
            res.memberships_scanned += sum(len(v) for v in mem.values())
            alive = alive_groups(conn, uid, c)
            supported = (len(alive) > 0) if alt_support else (len(alive) == len(mem))
            if not supported:
                conn.execute("UPDATE nodes SET state=? WHERE uid=? AND id=?", (descend_state, uid, c))
                if atomic:
                    _deny_content(conn, uid, c)
                denied.add(c)
                res.changed.append(c)
                queue.append(c)
                continue
            newly = [g for g in mem if g not in alive and not _group_dead_flag(conn, uid, c, g)]
            if newly:
                for g in newly:
                    _kill_group(conn, uid, c, g, atomic)
                    res.broken.append((c, g))
                if atomic:
                    _repoint(conn, uid, c, alive, res)
                queue.append(c)
    return res


# backwards-compatible name used by older call sites
def invalidate(conn, uid, targets, **kw):
    r = closure(conn, uid, targets, **kw)
    return r.changed, r.broken


def descendants(conn: sqlite3.Connection, uid: str, roots: Iterable[str]) -> list[str]:
    out, seen = [], set(roots)
    q = deque(roots)
    while q:
        p = q.popleft()
        for c in children_of(conn, uid, p):
            if c not in seen:
                seen.add(c)
                out.append(c)
                q.append(c)
    return out


# --------------------------------------------------------------------------- invariant
def check_content_invariant(conn: sqlite3.Connection, uid: str, require_denied_cleared: bool = True) -> list[str]:
    """Return violations of the content-level invariant (empty list = holds).

    I1  every ACTIVE derived node serves an alive group: the group's expression is
        not dead, its text equals the node payload, and each membership is alive;
    I2  every membership of a served group that is pinned to a parent expression
        refers to an alive expression of an ACTIVE or EVICTED parent;
    I3  (atomic mode) no REVOKED/INVALID node and no dead expression holds content.
    """
    v = []
    rows = conn.execute("SELECT id, kind, payload, expr_group FROM nodes WHERE uid=? AND state='ACTIVE'",
                        (uid,)).fetchall()
    for nid, kind, payload, eg in rows:
        mem = _memberships(conn, uid, nid)
        if not mem:
            continue
        if eg is None:
            v.append(f"I1 {nid}: derived node without served expression")
            continue
        e = conn.execute("SELECT text, dead FROM expressions WHERE uid=? AND node_id=? AND group_id=?",
                         (uid, nid, eg)).fetchone()
        if e is None or int(e[1]) == 1 or e[0] is None:
            v.append(f"I1 {nid}: served expression {eg} is dead or missing")
            continue
        if e[0].split("\x1e")[0] != payload:
            v.append(f"I1 {nid}: payload differs from served expression")
        for p, pe in mem.get(int(eg), []):
            if not _membership_alive(conn, uid, p, pe):
                v.append(f"I2 {nid}: served group {eg} depends on dead {p}#{pe}")
    if require_denied_cleared:
        n = conn.execute("SELECT COUNT(*) FROM nodes WHERE uid=? AND state IN ('REVOKED','INVALID') AND "
                         "(payload IS NOT NULL OR vector IS NOT NULL)", (uid,)).fetchone()[0]
        if n:
            v.append(f"I3 {n} denied nodes still hold content")
        n = conn.execute("SELECT COUNT(*) FROM expressions WHERE uid=? AND dead=1 AND text IS NOT NULL", (uid,)).fetchone()[0]
        if n:
            v.append(f"I3 {n} dead expressions still hold text")
    return v
