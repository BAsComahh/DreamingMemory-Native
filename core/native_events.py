"""Local LM maintenance only. Switch indexed documents and their actual atom
owners together. No change to the public atom-events grant or its semantics.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path

from ..storage import organize_store
from ..storage.sqlite_connection import BUSY_TIMEOUT_MS
from . import dreaming
from . import organize_atoms as atoms
from .memory_scope import adapter_sql, adapter_visible, plugin_origin_sql
from .utils.formatting import _MAX_INJECTION_ENTRY_CHARS, _compact_injection_text

# No copies of text in the receipt. Names in this table describe an exact
# ownership transfer, not a best-effort instruction to regenerate old facts.
_TABLE = """CREATE TABLE IF NOT EXISTS livingmemory_event_merges(
    batch INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL, request TEXT NOT NULL UNIQUE, fingerprint TEXT NOT NULL,
    manifest TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0)"""
_VOLATILE = {"access_count", "last_access_time", "importance"}
# A stored summary or source transcript may include a fact which has expired.
# Tools and chat receive only access markers, ranking fields and live evidence.
_HIT_FIELDS = (
    "session_id",
    "source_session_id",
    "scope_kind",
    "persona_id",
    "sender_id",
    "adapter_id",
    "status",
    "superseded_by",
    "visibility",
    "disclosed",
    "create_time",
    "importance",
    "last_access_time",
    "atom_types",
    "dream_event",
    "dream_restored",
)


def transaction(path, callback, *, write=False):
    url = Path(path).resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
    with (
        closing(sqlite3.connect(url, uri=True, timeout=BUSY_TIMEOUT_MS / 1000)) as db,
        db,
    ):
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        return callback(db)


def _exists(db):
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='livingmemory_event_merges'"
        ).fetchone()
        is not None
    )


class RebuildBlocked(RuntimeError):
    """A rebuild would discard the suspended documents needed by undo."""


def pending(db, scope=None):
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='livingmemory_event_stages'"
        ).fetchone()
        and db.execute(
            "SELECT 1 FROM livingmemory_event_stages WHERE ? IS NULL OR scope=? LIMIT 1",
            (scope, scope),
        ).fetchone()
    )


def _in_use(db):
    return (
        pending(db)
        or _exists(db)
        and db.execute(
            "SELECT 1 FROM livingmemory_event_merges WHERE undone=0 "
            "OR json_type(manifest, '$.cleanup') IS NOT NULL LIMIT 1"
        ).fetchone()
        is not None
    )


@asynccontextmanager
async def rebuilding(engine, path):
    # Both startup and manual maintenance funnel through these two rebuilds.
    # Mark the whole interval, including the preflight, before yielding control.
    tracked = type(getattr(engine, "_event_rebuilds", None)) is int
    if tracked:
        engine._event_rebuilds += 1
    try:
        if (tracked and engine._event_session is not None) or (
            Path(path).is_file() and await asyncio.to_thread(transaction, path, _in_use)
        ):
            raise RebuildBlocked(
                "请先撤销活动的原生事件批次并完成索引清理，退出离线维护后再重建。"
            )
        yield
    finally:
        if tracked:
            engine._event_rebuilds -= 1


async def protected_ids(db, ids, *, report=None):
    """Exclude active sources and outputs before destructive legacy operations."""
    if db is None or not ids:
        return set()
    slots = ",".join("?" for _ in ids)
    ownership, params = adapter_sql("d.metadata")
    staged = set()
    if await db.execute_fetchall(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='livingmemory_event_stages'"
    ):
        rows = await db.execute_fetchall(
            f"SELECT s.memory_id, (d.doc_id=s.uid AND {ownership}) "
            "FROM livingmemory_event_stages s LEFT JOIN documents d ON d.id=s.memory_id "
            f"WHERE s.memory_id IN ({slots})",
            (*params, *ids),
        )
        staged = {int(r[0]) for r in rows}
        if report is not None:
            report["cleanup_pending_ids"].extend(
                int(k) for k, visible in rows if visible
            )
    if not await db.execute_fetchall(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='livingmemory_event_merges'"
    ):
        return staged
    rows = await db.execute_fetchall(
        f"SELECT d.id,b.undone,({ownership}) FROM documents d JOIN livingmemory_event_merges b "
        f"ON b.request=json_extract(d.metadata,'$.dream_event') "
        f"WHERE d.id IN ({slots}) AND (b.undone=0 OR json_type(b.manifest,'$.cleanup') IS NOT NULL)",
        (*params, *ids),
    )
    if report is not None:
        for key, undone, visible in rows:
            if visible and key not in staged:
                field = "cleanup_pending_ids" if undone else "active_event_ids"
                report[field].append(int(key))
    return staged | {int(r[0]) for r in rows}


def receipt(row):
    data = json.loads(row["manifest"])
    return {
        "batch": row["batch"],
        "ids": [i[0] for i in data["outputs"]],
        "undone": bool(row["undone"]),
        **({"cleanup_pending": True} if data.get("cleanup") else {}),
    }


def lookup(db, request, fingerprint):
    if not _exists(db):
        return None
    row = db.execute(
        "SELECT * FROM livingmemory_event_merges WHERE request=?", (request,)
    ).fetchone()
    if row and row["fingerprint"] != fingerprint:
        raise ValueError("Event request ID already used for a different plan")
    return receipt(row) if row else None


def ensure_fresh(db, request):
    # An interrupted index write must not be silently retried as a new batch.
    if db.execute(
        "SELECT 1 FROM documents WHERE json_extract(metadata,'$.dream_event')=? LIMIT 1",
        (request,),
    ).fetchone():
        raise ValueError("Uncommitted event staging found; inspect the isolated copy")


def _usable(db, p, installed):
    meta = p.metadata
    return (
        adapter_visible(meta)
        and not meta.get("dream_event")
        and bool(meta.get("atom_types"))
        and len({f.content for f in p.facts}) == len(p.facts)
        and not (
            installed
            and db.execute(
                "SELECT 1 FROM organize_atom_parents WHERE parent_uid=?", (p.uid,)
            ).fetchone()
        )
    )


def selection(db, ids, origin, persona):
    scope = atoms.atom_scope(origin, persona)
    installed = organize_store.installed(db.execute(organize_store.TABLES))
    current = atoms.parents(db, ids, origin, persona)
    if set(current) != set(ids):
        raise ValueError("Missing or ineligible event sources")
    if not all(_usable(db, p, installed) for p in current.values()):
        raise ValueError("Ambiguous, bound or unowned source")
    return _ordered(scope, current)


def _ordered(scope, current):
    ordered = sorted(current, key=lambda k: (current[k].metadata["create_time"], k))
    version = atoms._digest([scope, [(k, current[k].version) for k in ordered]])
    return {k: current[k] for k in ordered}, version


def preview(db, ids, origin, persona):
    current, revision = selection(db, ids, origin, persona)
    return _items(current, revision)


def _items(current, revision):
    return {"revision": revision, "items": [p.item(k) for k, p in current.items()]}


def dream_preview(
    db, origin, persona, request_id, *, automatic=False, confirming=False
):
    """Count eligible parents, not fragments. Never sample other scopes to fill a page."""
    scope = atoms.atom_scope(origin, persona)
    receipts = _exists(db)
    # Any unresolved stage reserves numeric ids in the shared indexes. Do not
    # spend another scope's daily attempt while reserve() would refuse it.
    if pending(db):
        return {"status": "maintenance"}, None
    if (
        receipts
        and db.execute(
            "SELECT 1 FROM livingmemory_event_merges "
            "WHERE scope=? AND json_type(manifest,'$.cleanup') IS NOT NULL LIMIT 1",
            (scope,),
        ).fetchone()
    ):
        return {"status": "maintenance"}, None

    # Before the first successful switch even the receipts table may be absent.
    orphan = (
        "SELECT 1 FROM documents d WHERE json_extract(d.metadata,'$.session_id')=? "
        "AND json_extract(d.metadata,'$.persona_id')=? "
        "AND json_type(d.metadata,'$.dream_event') IS NOT NULL"
    )
    args = [origin, persona]
    if receipts:
        orphan += (
            " AND NOT EXISTS (SELECT 1 FROM livingmemory_event_merges b "
            "WHERE b.request=json_extract(d.metadata,'$.dream_event') AND b.scope=?)"
        )
        args.append(scope)
    if db.execute(orphan + " LIMIT 1", args).fetchone():
        return {"status": "maintenance"}, None
    if receipts:
        row = db.execute(
            "SELECT batch,manifest,undone FROM livingmemory_event_merges WHERE scope=? AND request=?",
            (scope, atoms._digest([origin, persona, request_id])),
        ).fetchone()
        if row:
            if automatic:
                prior = receipt({"batch": row[0], "manifest": row[1], "undone": row[2]})
                return {"status": "done", "receipt": prior}, None
            return {"status": "done"}, None

    if automatic and not confirming:
        prior = dreaming.previous(db, scope, request_id)
        if prior:
            return {"status": prior}, None
    seen = dreaming.seen_reader(db, scope) if automatic else None
    budget = dreaming.PageBudget() if automatic else None
    unseen = False
    count = 0
    installed = organize_store.installed(db.execute(organize_store.TABLES))
    clause, params = plugin_origin_sql("d.metadata", origin)
    # Exclude both active and undone public bindings before loading atoms.
    # A lookup per parent otherwise adds a round trip per historical record.
    if installed:
        clause = (
            f"({clause}) AND NOT EXISTS (SELECT 1 FROM organize_atom_parents "
            "WHERE parent_uid=d.doc_id)"
        )
    candidates = db.execute(
        f"""SELECT d.id FROM documents d INDEXED BY idx_doc_create_time WHERE {clause}
            AND json_extract(d.metadata,'$.session_id')=?
            AND json_extract(d.metadata,'$.persona_id')=?
            AND json_type(d.metadata,'$.dream_restored') IS NULL
            AND json_type(d.metadata,'$.dream_event') IS NULL
            ORDER BY COALESCE(CAST(json_extract(d.metadata, '$.create_time') AS REAL), 0), d.id""",
        (*params, origin, persona),
    )
    current = budget.current if budget else {}
    while len(current) < 20 and (rows := candidates.fetchmany(20)):
        page = atoms.parents(db, [row[0] for row in rows], origin, persona)
        reviewed = seen(page) if seen else set()
        for key, parent in page.items():
            # Complete coverage requires space for a second source and each
            # indivisible fact. Separate short parts may still span many entries.
            if (
                _usable(db, parent, installed=False)  # Already filtered by SQL.
                and len(parent.facts) < 256
                and all(
                    len(_compact_injection_text(f.content, ()))
                    <= _MAX_INJECTION_ENTRY_CHARS
                    for f in parent.facts
                )
            ):
                count += 1
                if budget and key in reviewed:
                    budget.remember_bridge(key, parent)
                    continue
                unseen = True
                if budget:
                    budget.offer(key, parent)
                else:
                    current[key] = parent
                if len(current) == 20:
                    break
    if count < 11:
        return {"status": "few", "count": count}, None
    if not unseen:
        return {"status": "unchanged"}, None
    # Keep a short connection to previously reviewed material. Old sources
    # alone cannot form an event and never displace an unseen source.
    if budget and len(current) < 11:
        budget.add_bridges()
    if len(current) < 2:
        return {"status": "few", "count": len(current)}, None
    page = {"status": "ready", **_items(*_ordered(scope, current))}
    if budget:
        page["reviewed"] = budget.reviewed
        budget.check(page)
        page["review_keys"] = [dreaming.review_key(p) for p in current.values()]
    return page, atoms.earliest(current)


def _identities(metas):
    by_sender = {
        str(i["sender_id"]): i
        for m in metas
        for i in m.get("participant_identities") or ()
    }
    return list(by_sender.values())


def plan(db, ids, revision, groups, origin, persona):
    current, version = selection(db, ids, origin, persona)
    if version != revision:
        raise ValueError("Event preview is stale")
    # Reuse the private atom contract, including complete coverage of every
    # selected parent and explicit standalone remainders.
    positions = {p.uid: k for k, p in current.items()}
    facts = {f.atom_id: f for p in current.values() for f in p.facts}
    events = {}
    for uid, aid, _, event, _ in atoms._entries(current, groups):
        events.setdefault(event, []).append((positions[uid], aid))
    if len(events) > 20:
        raise ValueError("Too many event outputs")
    result = []
    for refs in events.values():
        keys = list(dict.fromkeys(k for k, _ in refs))
        metas = [current[k].metadata for k in keys]
        parts = [facts[aid].content for _, aid in refs]
        if len(set(parts)) != len(parts):
            raise ValueError("Indistinguishable facts in one event")
        types = {
            db.execute(
                "SELECT atom_type FROM memory_atoms WHERE id=?", (aid,)
            ).fetchone()[0]
            for _, aid in refs
        }
        metadata = {
            "status": "archived",  # Not selectable until the entire batch commits.
            "adapter_id": origin.partition(":")[0],
            "source_session_id": origin,
            "summary_schema_version": "v2",
            "key_facts": parts,
            "atom_types": sorted(types),
            "consolidated_from": keys,
            "time_tags": list(
                dict.fromkeys(t for m in metas for t in m.get("time_tags") or ())
            ),
            "participant_identities": _identities(metas),
            "create_time": max(m["create_time"] for m in metas),
            "importance": max(float(m.get("importance", 0.5)) for m in metas),
        }
        result.append((refs, metadata))
    return result


def _seal(uid, meta):
    return atoms._digest([uid, {k: v for k, v in meta.items() if k not in _VOLATILE}])


def _doc(db, key):
    row = db.execute(
        "SELECT doc_id,metadata FROM documents WHERE id=?", (key,)
    ).fetchone()
    if not row or not row[0]:
        raise ValueError("Event document is missing")
    return row[0], json.loads(row[1])


def _save(db, key, uid, meta):
    db.execute(
        "UPDATE documents SET metadata=? WHERE id=? AND doc_id=?",
        (json.dumps(meta, ensure_ascii=False, allow_nan=False), key, uid),
    )
    return [key, _seal(uid, meta)]


def _identity(row):
    # Lifecycle fields may change in either direction while X owns the fact.
    return atoms._digest(
        [
            row[k]
            for k in (
                "id",
                "created_at",
                "atom_type",
                "content",
                "session_id",
                "persona_id",
                "metadata",
            )
        ]
    )


def _check_documents(db, records):
    for key, stamp in records:
        uid, meta = _doc(db, key)
        if _seal(uid, meta) != stamp or not adapter_visible(meta):
            raise ValueError("Changed event document or owner")


def _bodies(db, records):
    return [
        [
            key,
            atoms._digest(
                db.execute("SELECT text FROM documents WHERE id=?", (key,)).fetchone()[
                    0
                ]
            ),
        ]
        for key, _ in records
    ]


def managed(meta):
    return isinstance(meta, dict) and (
        "dream_event" in meta or "dream_restored" in meta
    )


def in_scope(meta, origin, persona):
    """A shared or additional scope cannot stand in for the original private chat."""
    return not managed(meta) or (
        isinstance(origin, str)
        and bool(origin)
        and isinstance(persona, str)
        and bool(persona)
        and meta.get("session_id") == origin
        and meta.get("persona_id") == persona
    )


def _live(db, key, meta):
    """Validate provenance without reading a sibling document's body."""
    uid, current = _doc(db, key)
    if (
        current.get("status") != "active"
        or current.get("superseded_by") is not None
        or not current.get("atom_types")
        or not adapter_visible(current)
        or any(
            current.get(field) != meta.get(field)
            for field in (
                "dream_event",
                "dream_restored",
                "session_id",
                "persona_id",
                "adapter_id",
            )
        )
    ):
        return None
    token = current.get("dream_event")
    if token is None and current.get("dream_restored") is True:
        # An undone source still needs its own active atoms. Never substitute
        # the old document text, even when every atom has since disappeared.
        rows = atoms.parents(db, [key], current["session_id"], current["persona_id"])
        parent = rows.get(key)
        if not parent:
            return None
        return [(f.atom_id, f.content, f.expires, current, key) for f in parent.facts]
    if not token or not _exists(db):
        return None
    row = db.execute(
        "SELECT manifest FROM livingmemory_event_merges WHERE request=? AND undone=0",
        (token,),
    ).fetchone()
    if not row:
        return None
    data = json.loads(row[0])
    if dict(data["outputs"]).get(key) != _seal(uid, current):
        return None
    sources = dict(data["sources"])
    expected = {i: (src, stamp) for i, src, dest, stamp in data["moves"] if dest == key}
    cursor = db.execute("SELECT * FROM memory_atoms WHERE parent_memory_id=?", (key,))
    cursor.row_factory = sqlite3.Row
    facts = {f["id"]: f for f in cursor}
    if facts.keys() != expected.keys():
        return None
    parents = {}
    live = []
    for aid, (src, stamp) in expected.items():
        if src not in parents:
            origin_uid, origin_meta = _doc(db, src)
            if _seal(origin_uid, origin_meta) != sources[src] or not adapter_visible(
                origin_meta
            ):
                return None
            parents[src] = origin_meta
        fact = facts[aid]
        if _identity(fact) != stamp:
            return None
        if fact["status"] == "active" and fact["expires_at"] > time.time():
            live.append((aid, fact["content"], fact["expires_at"], parents[src], src))
    return live


def live_view(db, key, meta):
    try:
        rows = _live(db, key, meta)
    except (ValueError, TypeError, KeyError):
        return None
    if not rows:
        return None
    ids, contents, deadlines, metas, owners = zip(*rows, strict=True)
    visible = {k: meta[k] for k in _HIT_FIELDS if k in meta}
    if meta.get("dream_event"):
        visible["consolidated_from"] = list(dict.fromkeys(owners))
        # A parent spanning several days cannot date any individual fact.
        # Keep provenance aligned with the *surviving* atoms, never with the
        # published summary, which may also cover forgotten facts.
        sources = []
        for aid, owner, parent in zip(ids, owners, metas, strict=True):
            day = atoms.source_day(parent)
            sources.append({"atom_id": aid, "source_id": owner, "date": day})
        visible["fact_sources"] = sources
        live_tags = list(dict.fromkeys(s["date"] for s in sources if s["date"]))
    else:
        live_tags = list(dict.fromkeys(metas[0].get("time_tags") or ()))
        if isinstance(topics := metas[0].get("topics"), list):
            # Restore a label only when a surviving sentence still says it.
            visible["topics"] = [
                tag
                for tag in topics
                if isinstance(tag, str)
                and tag.strip()
                and any(tag in body for body in contents)
            ]
    return (
        "\n".join(dict.fromkeys(contents)),
        {
            **visible,
            "participant_identities": _identities(metas),
            "time_tags": live_tags,
            "key_facts": list(contents),
            "retrieved_atom_ids": list(ids),
        },
        min(deadlines),
    )


def _move(db, aid, old, new):
    if (
        db.execute(
            "UPDATE memory_atoms SET parent_memory_id=? WHERE id=? AND parent_memory_id=?",
            (new, aid, old),
        ).rowcount
        != 1
    ):
        raise ValueError("Event atom no longer belongs to the selected document")


def activate(db, args, request, fingerprint, staged, graph_documents):
    prior = lookup(db, request, fingerprint)
    if prior:
        return prior
    origin, persona = args[-2:]
    plans = plan(db, *args)
    sources, outputs, moves = [], [], []
    deadlines = []
    for (refs, expected), (key, expected_uid) in zip(plans, staged, strict=True):
        uid, meta = _doc(db, key)
        text = db.execute("SELECT text FROM documents WHERE id=?", (key,)).fetchone()[0]
        if (
            uid != expected_uid
            or meta.get("dream_event") != request
            or meta.get("session_id") != origin
            or meta.get("persona_id") != persona
            or text != " ".join(expected["key_facts"])
            or any(meta.get(k) != v for k, v in expected.items())
            or db.execute(
                "SELECT 1 FROM memory_atoms WHERE parent_memory_id=?", (key,)
            ).fetchone()
        ):
            raise ValueError("Changed staged event")
        meta["status"] = "active"
        meta.pop("dream_stage", None)
        outputs.append(_save(db, key, uid, meta))
        for old, aid in refs:
            row = db.execute("SELECT * FROM memory_atoms WHERE id=?", (aid,)).fetchone()
            deadlines.append(row["expires_at"])
            moves.append([aid, old, key, _identity(row)])
            _move(db, aid, old, key)
    for old in sorted({m[1] for m in moves}):
        uid, meta = _doc(db, old)
        meta.update(status="archived", dream_event=request)
        sources.append(_save(db, old, uid, meta))
    manifest = {
        "sources": sources,
        "outputs": outputs,
        "moves": moves,
        "bodies": _bodies(db, sources + outputs),
        "graph_documents": graph_documents,
    }
    db.execute(_TABLE)
    db.execute(
        "INSERT INTO livingmemory_event_merges(scope,request,fingerprint,manifest) VALUES(?,?,?,?)",
        (atoms.atom_scope(origin, persona), request, fingerprint, json.dumps(manifest)),
    )
    if min(deadlines) <= time.time():
        raise ValueError("Event atom expired before commit")
    return lookup(db, request, fingerprint)


def is_stage(db, key, uid, request):
    found, meta = _doc(db, key)
    return (
        found == uid
        and meta.get("dream_event") == request
        and meta.get("status") == "archived"
        and not db.execute(
            "SELECT 1 FROM memory_atoms WHERE parent_memory_id=?", (key,)
        ).fetchone()
    )


def check_indexes(db, indexed, keys):
    slots = ",".join("?" for _ in keys)
    fts = {
        int(row[0])
        for row in db.execute(
            f"SELECT doc_id FROM livingmemory_memories_fts WHERE doc_id IN ({slots})",
            keys,
        )
    }
    if not set(keys).issubset(indexed & fts):
        raise ValueError("Missing event vector or full-text entry")


def _batch(db, origin, persona, batch):
    scope = atoms.atom_scope(origin, persona)
    if not _exists(db):
        raise ValueError("No event batch")
    row = db.execute(
        "SELECT * FROM livingmemory_event_merges WHERE scope=? AND batch=?",
        (scope, batch),
    ).fetchone()
    if not row:
        raise ValueError("No matching event batch")
    return row


def _graph_rows(db, keys):
    slots = ",".join("?" for _ in keys)
    return [
        list(r)
        for r in db.execute(
            f"SELECT id,source_memory_id,vector_doc_id FROM graph_entries "
            f"WHERE source_memory_id IN ({slots}) ORDER BY id",
            keys,
        )
    ]


def undo(db, origin, persona, batch, indexed):
    row = _batch(db, origin, persona, batch)
    if row["undone"]:
        return receipt(row)
    if db.execute(
        "SELECT 1 FROM livingmemory_event_merges WHERE scope=? AND batch>? AND undone=0",
        (row["scope"], batch),
    ).fetchone():
        raise ValueError("Undo the latest active event batch first")
    data = json.loads(row["manifest"])
    _check_documents(db, data["sources"] + data["outputs"])
    if data.get("bodies") != _bodies(db, data["sources"] + data["outputs"]):
        raise ValueError("Changed event text")
    check_indexes(db, indexed, [k for k, _ in data["sources"]])
    for key, _ in data["outputs"]:
        expected = {i: stamp for i, _, dest, stamp in data["moves"] if dest == key}
        found = {
            a["id"]: _identity(a)
            for a in db.execute(
                "SELECT * FROM memory_atoms WHERE parent_memory_id=?", (key,)
            )
        }
        if found != expected:
            raise ValueError("Changed event atoms")
    for key, _ in data["sources"]:
        if db.execute(
            "SELECT 1 FROM memory_atoms WHERE parent_memory_id=? "
            "AND status='active' AND expires_at>? LIMIT 1",
            (key, time.time()),
        ).fetchone():
            raise ValueError("Source gained new active facts")
    for aid, old, new, _ in data["moves"]:
        _move(db, aid, new, old)
    retired = []
    for key, _ in data["outputs"]:
        uid, meta = _doc(db, key)
        meta["status"] = "archived"
        retired.append(_save(db, key, uid, meta))
    for key, _ in data["sources"]:
        uid, meta = _doc(db, key)
        del meta["dream_event"]
        # Even after undo, a disabled atom store must not reveal a stale summary.
        meta.update(status="active", dream_restored=True)
        _save(db, key, uid, meta)
    data["cleanup"] = {
        "retired": retired,
        "graph": _graph_rows(db, [k for k, _ in retired]),
    }
    db.execute(
        "UPDATE livingmemory_event_merges SET undone=1,manifest=? WHERE batch=?",
        (json.dumps(data), batch),
    )
    return {**receipt(row), "undone": True, "cleanup_pending": True}


def retired(db, origin, persona, batch, *, finish=False):
    """Revalidate the retired X documents before removing derived search data."""
    row = _batch(db, origin, persona, batch)
    data = json.loads(row["manifest"])
    if not row["undone"] or not data.get("cleanup"):
        raise ValueError("No pending cleanup")
    cleanup = data["cleanup"]
    records = cleanup["retired"]
    keys = [key for key, _ in records]
    if keys != receipt(row)["ids"]:
        raise ValueError("Unexpected cleanup target")
    _check_documents(db, records)
    bodies = dict(data["bodies"])
    for key, digest in _bodies(db, records):
        uid, _ = _doc(db, key)
        if bodies.get(key) != digest or not is_stage(db, key, uid, row["request"]):
            raise ValueError("Changed retired event")
    current = _graph_rows(db, keys)
    if current and current != cleanup["graph"]:
        raise ValueError("Changed graph ownership")
    if not finish:
        for _, key, gid in cleanup["graph"]:
            if (
                gid is not None
                and db.execute(
                    "SELECT 1 FROM graph_entries WHERE vector_doc_id=? AND source_memory_id<>?",
                    (gid, key),
                ).fetchone()
            ):
                raise ValueError("Shared retired graph vector")
        return cleanup["graph"], bool(current), data.get("graph_documents")
    if current or any(
        db.execute(
            "SELECT 1 FROM graph_edges WHERE source_memory_id=? LIMIT 1", (k,)
        ).fetchone()
        for k in keys
    ):
        raise ValueError("Retired graph data still present")
    if any(
        db.execute(
            "SELECT 1 FROM livingmemory_graph_entries_fts WHERE entry_id=? LIMIT 1",
            (i,),
        ).fetchone()
        for i, _, _ in cleanup["graph"]
    ):
        raise ValueError("Retired graph full-text entry still present")
    db.executemany(
        "DELETE FROM livingmemory_memories_fts WHERE doc_id=?", [(k,) for k in keys]
    )
    if any(
        db.execute(
            "SELECT 1 FROM livingmemory_memories_fts WHERE doc_id=? LIMIT 1", (k,)
        ).fetchone()
        for k in keys
    ):
        raise ValueError("Retired full-text entry still present")
    del data["cleanup"]
    db.execute(
        "UPDATE livingmemory_event_merges SET manifest=? WHERE batch=?",
        (json.dumps(data), batch),
    )
    return receipt(_batch(db, origin, persona, batch))
