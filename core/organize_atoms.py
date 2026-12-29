"""Host-owned links between *existing* live facts in one private conversation.

No derivative document, embedding, text copy or change of atom ownership. Parent
and part numbers are a review protocol only. A committed link names the actual
atom and immutable parent UUID, including when another part later disappears.
"""

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from threading import RLock

from ..storage.organize_replacement import document_stamp
from ..storage.organize_store import OrganizeStore
from .organize_service import Access, OrganizeService, Source, _digest
from .utils.formatting import _MAX_INJECTION_ENTRY_CHARS, _compact_injection_text


def atom_scope(origin, persona):
    return _digest(["atom-events-v1", origin, persona])


def _read_snapshot(path, read):
    # Transfer this private connection only after the worker has finished.
    # A transaction held open across the handoff would mask other commits.
    db = sqlite3.connect(path, uri=True, timeout=0, check_same_thread=False)
    try:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        result, expiry = read(db)
        db.rollback()
        return result, db, version, expiry
    except BaseException:
        db.close()
        raise


async def guarded_read(engine, path, read, check_access, *, project=None):
    result, db, version, expiry = await asyncio.to_thread(_read_snapshot, path, read)
    with closing(db):
        if project is not None:
            result = await project(result)
        # One nonblocking version probe on the original connection after the
        # last await. No page or injection crosses a concurrent revocation.
        if (
            not await check_access()
            or (
                expiry is not None
                and (not engine.atom_enabled or expiry <= time.time())
            )
            or db.execute("PRAGMA data_version").fetchone()[0] != version
        ):
            raise PermissionError("Atom access or snapshot changed")
        return result


def earliest(rows):
    return min((f.expires for p in rows.values() for f in p.facts), default=None)


def _owned(meta, origin, persona, *, atom=False):
    # The host can load its normal chat handler without the optional
    # plugin-service types. Resolve them only when atom events are in use.
    from .plugin_recall import _visible

    if not isinstance(meta, dict):
        return False
    # Atom ownership lives in columns. A second, conflicting claim in
    # imported metadata must never override the columns or the parent.
    if atom:
        meta = {"session_id": origin, "persona_id": persona, **meta}
    sender = origin.split(":", 2)[-1]
    window = meta.get("source_window")
    if window is not None and (
        not isinstance(window, dict)
        or window.get("session_id", origin) != origin
        or window.get("source_session_id", origin) != origin
        or window.get("persona_id", persona) != persona
        or window.get("adapter_id", origin.partition(":")[0])
        != origin.partition(":")[0]
    ):
        return False
    if not (
        _visible(meta, origin, persona)
        and meta.get("session_id") == origin
        and str(meta.get("sender_id", sender)) == sender
        and meta.get("scope_kind", "session") == "session"
        and meta.get("status", "active") == "active"
        and meta.get("superseded_by") is None
        and meta.get("disclosed", True) is True
        and not meta.get("organize_batch")
        and (atom or isinstance(meta.get("create_time"), (int, float)))
        and isinstance(meta.get("time_tags") or [], list)
        and all(isinstance(tag, str) for tag in meta.get("time_tags") or ())
    ):
        return False
    identities = meta.get("participant_identities") or []
    if not isinstance(identities, list) or (
        meta.get("participants") and not identities
    ):
        return False
    for identity in identities:
        if not isinstance(identity, dict) or not identity.get("sender_id"):
            return False
        if identity.get("is_bot") is not True and str(identity["sender_id"]) != sender:
            return False
    return True


@dataclass(frozen=True)
class Fact:
    atom_id: int
    content: str
    stamp: str
    expires: float


@dataclass
class Parent:
    uid: str
    metadata: dict
    facts: list[Fact]

    def source(self, key):
        parts = tuple(
            f.content + ("\n" if i + 1 < len(self.facts) else "")
            for i, f in enumerate(self.facts)
        )
        version = _digest([(f.stamp, f.expires) for f in self.facts])
        return Source(key, version, parts)


def parents(db, ids, origin, persona):
    """Read the current fact IDs directly. The host display may deduplicate lines."""
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    rows = db.execute(
        f"""SELECT d.id,d.doc_id,d.text,d.metadata,
                   a.id,a.content,a.session_id,a.persona_id,a.metadata,
                   a.created_at,a.expires_at,a.status
            FROM documents d JOIN memory_atoms a ON d.id=a.parent_memory_id
            WHERE d.id IN ({marks}) ORDER BY d.id,a.id""",
        tuple(ids),
    )
    now = time.time()
    result: dict[int, Parent] = {}
    versions = {}
    invalid = set()
    for (
        key,
        uid,
        text,
        raw,
        atom_id,
        content,
        owner,
        role,
        atom_meta,
        born,
        expires,
        status,
    ) in rows:
        if key in invalid or status != "active" or not expires > now:
            continue
        if key not in result:
            meta = json.loads(raw)
            if not uid or not _owned(meta, origin, persona):
                invalid.add(key)
                continue
            result[key] = Parent(uid, meta, [])
            versions[key] = document_stamp(text, meta)
        parent = result[key]
        atom = json.loads(atom_meta or "{}")
        if not (
            owner == origin
            and role == persona
            and _owned(atom, origin, persona, atom=True)
            and atom.get("adapter_id") == parent.metadata.get("adapter_id")
            and isinstance(content, str)
            and content.strip()
        ):
            invalid.add(key)
            continue
        stamp = _digest(
            [uid, key, versions[key], atom_id, born, content, owner, role, atom]
        )
        parent.facts.append(Fact(atom_id, content, stamp, expires))
    return {k: result[k] for k in ids if k not in invalid and k in result}


def _install(db):
    db.execute(
        """CREATE TABLE IF NOT EXISTS organize_atom_refs (
            scope TEXT NOT NULL, revision INTEGER NOT NULL,
            parent_uid TEXT NOT NULL, atom_id INTEGER NOT NULL,
            stamp TEXT NOT NULL, event_id TEXT NOT NULL, position INTEGER NOT NULL,
            key_id INTEGER NOT NULL, issued REAL NOT NULL,
            PRIMARY KEY (parent_uid, atom_id))"""
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_atom_refs_scope ON organize_atom_refs(scope,revision)"
    )


def _pending(db, ids, scope, origin, persona):
    installed = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='organize_atom_refs'"
    ).fetchone()
    if (
        not installed
        and db.execute(
            "SELECT 1 FROM organize_revisions WHERE scope=? LIMIT 1", (scope,)
        ).fetchone()
    ):
        raise ValueError("Missing atom reference store")
    current = parents(db, ids, origin, persona)
    if not current:
        return current
    if installed:
        uids = [p.uid for p in current.values()]
        marks = ",".join("?" for _ in uids)
        taken = {
            row[0]
            for row in db.execute(
                f"SELECT DISTINCT parent_uid FROM organize_atom_refs WHERE parent_uid IN ({marks})",
                tuple(uids),
            )
        }
        current = {k: p for k, p in current.items() if p.uid not in taken}
    # Duplicate visible text is displayed once by recent(). No unique mapping
    # to a source ordinal exists, so leave that whole parent with the host.
    return {
        k: p
        for k, p in current.items()
        if len({f.content for f in p.facts}) == len(p.facts)
    }


def _insert(db, plan, current, key):
    joined = {
        doc
        for refs in plan.events.values()
        if len({r[0] for r in refs}) > 1
        for doc, _, _ in refs
    }
    if not joined:
        raise ValueError("No cross-document atom event")
    _install(db)
    rows = []
    for event, refs in plan.events.items():
        body = " ".join(current[k].facts[i].content for k, _, i in refs)
        if len(_compact_injection_text(body, ())) > _MAX_INJECTION_ENTRY_CHARS:
            raise ValueError("Atom event too long")
        for i, (doc, _, index) in enumerate(refs):
            if doc not in joined:
                raise ValueError("Unrelated atom source")
            parent = current[doc]
            fact = parent.facts[index]
            rows.append(
                (
                    plan.scope,
                    plan.revision + 1,
                    parent.uid,
                    fact.atom_id,
                    fact.stamp,
                    event,
                    i,
                    key.id,
                    key.created_at,
                )
            )
    db.executemany("INSERT INTO organize_atom_refs VALUES (?,?,?,?,?,?,?,?,?)", rows)


def execute(
    db: sqlite3.Connection, method, args, grant, key, origin, persona, ids, check
):
    """Use the existing revision, idempotency and BEGIN IMMEDIATE protocol."""
    scope = atom_scope(origin, persona)

    def snapshot():
        check()
        return _pending(db, ids, scope, origin, persona)

    def sources(rows):
        return tuple(p.source(k) for k, p in rows.items())

    def validate():
        if sources(snapshot()) != bound.sources:
            raise ValueError("Atom snapshot changed")

    store = OrganizeStore(db, before_write=validate)
    current = snapshot()
    bound = Access(scope, sources(current), automatic=True, replace=True)
    service = OrganizeService(store, lambda *_: bound, RLock())
    if method == "pending":
        page = service.pending(grant, origin, *args)
        for item in page["items"]:
            parent = current[item["id"]]
            item["time_tags"] = list(parent.metadata.get("time_tags") or ())
        return page, earliest(current)
    if method == "undo":

        def unlink():
            deleted = db.execute(
                "DELETE FROM organize_atom_refs WHERE scope=? AND revision=?",
                (scope, args[1]),
            )
            if not deleted.rowcount:
                raise ValueError("Missing atom batch")

        return service.undo(grant, origin, *args, apply=unlink), True
    plan = service.prepare(grant, origin, *args)
    if isinstance(plan, int):
        return plan, False
    # Keep no text or active links in history. Even a repaired legacy
    # parent without atom_types must not reveal a stale summary after undo.
    uids = sorted({current[k].uid for refs in plan.events.values() for k, _, _ in refs})
    receipt = store.commit(
        scope,
        plan.revision,
        args[1],
        plan.fingerprint,
        json.dumps({"parents": uids}),
        apply=lambda: _insert(db, plan, current, key),
    )
    return receipt, True
