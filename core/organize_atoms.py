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
from datetime import date
from hashlib import sha256
from uuid import uuid4

from ..storage import organize_store as store
from .utils.formatting import _MAX_INJECTION_ENTRY_CHARS, _compact_injection_text


def source_day(parent):
    """Return a single canonical calendar day only, never infer an event date."""
    tags = parent.get("time_tags")
    if isinstance(tags, list) and len(tags) == 1 and isinstance(tags[0], str):
        try:
            if (
                len(tags[0]) == 10
                and date.fromisoformat(tags[0]).isoformat() == tags[0]
            ):
                return tags[0]
        except ValueError:
            pass
    return None


def _digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def atom_scope(origin, persona):
    return _digest(["atom-events", origin, persona])


def available(engine):
    return engine.atom_enabled and engine.atom_store is not None


def _read_snapshot(path, read):
    db = sqlite3.connect(path, uri=True, timeout=1, check_same_thread=False)
    try:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        db.execute("BEGIN")
        result, expiry = read(db)
        db.rollback()
        db.execute("PRAGMA busy_timeout=0")
        return result, db, version, expiry
    except BaseException:
        db.close()
        raise


async def guarded_read(engine, path, read, check_access):
    """No await between the last version check and returning the selected facts.

    A commit elsewhere is a reason to refresh the selected rows once, not a
    reason to discard this conversation. Never return a changed preview.
    """
    first = None
    for attempt in range(2):
        result, db, version, expiry = await asyncio.to_thread(
            _read_snapshot, path, read
        )
        with closing(db):
            if not await check_access() or (
                expiry is not None and (not available(engine) or expiry <= time.time())
            ):
                break
            if attempt and result != first:
                break
            if db.execute("PRAGMA data_version").fetchone()[0] == version:
                return result
            first = result
    raise PermissionError("Atom access or snapshot changed")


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

    @property
    def version(self):
        return _digest([(f.stamp, f.expires) for f in self.facts])

    def item(self, key):
        return {
            "id": key,
            "version": self.version,
            "parts": [f.content for f in self.facts],
            "time_tags": list(self.metadata.get("time_tags") or ()),
        }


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
            # Reading a document updates counters, not its identity.
            stable = {
                k: v
                for k, v in meta.items()
                if k not in ("access_count", "last_access_time", "importance")
            }
            versions[key] = _digest([text, stable])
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


def _pending(db, ids, scope, origin, persona, installed):
    current = parents(db, ids, origin, persona)
    if installed and current:
        uids = tuple(p.uid for p in current.values())
        taken = {
            row[0]
            for row in db.execute(
                f"""SELECT parent_uid FROM organize_atom_parents
                    WHERE parent_uid IN ({",".join("?" for _ in uids)})
                      AND (revision IS NOT NULL OR scope!=?)""",
                (*uids, scope),
            )
        }
        current = {k: p for k, p in current.items() if p.uid not in taken}
    # Native atom recall deduplicates equal lines. They are ambiguous by ordinal.
    return {
        k: p
        for k, p in current.items()
        if len({f.content for f in p.facts}) == len(p.facts)
    }


def _page(current, revision, batch, cursor, limit):
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit")
    offset = 0
    if cursor is not None:
        if type(cursor) is not list or len(cursor) != 2 or cursor[0] != revision:
            raise ValueError("restart pagination")
        offset = cursor[1]
        if type(offset) is not int or not 0 < offset < len(current):
            raise ValueError("cursor")
    page = list(current.items())[offset : offset + limit]
    end = offset + len(page)
    return {
        "revision": revision,
        "batch": batch,
        "next": [revision, end] if end < len(current) else None,
        "items": [parent.item(k) for k, parent in page],
    }


def _entries(current, groups):
    """Require a partition of each selected parent, never client-supplied text."""
    if type(groups) is not list or not 1 <= len(groups) <= 256:
        raise ValueError("groups")
    order = {k: i for i, k in enumerate(current)}
    used, joined, rows = set(), set(), []
    for group in groups:
        if type(group) is not list or len(group) != 2:
            raise ValueError("group")
        target, refs = group
        if type(refs) is not list or not refs or len(used) + len(refs) > 256:
            raise ValueError("references")
        for ref in refs:
            if (
                type(ref) is not list
                or len(ref) != 2
                or any(type(n) is not int for n in ref)
            ):
                raise ValueError("reference")
            key, i = ref
            if (
                key not in current
                or not 0 <= i < len(current[key].facts)
                or (key, i) in used
            ):
                raise ValueError("unknown or duplicate fragment")
            used.add((key, i))
        docs = {k for k, _ in refs}
        if target is None and len(docs) > 1:
            joined.update(docs)
        elif target != "standalone" or any(
            k != refs[0][0] or i != refs[0][1] + j for j, (k, i) in enumerate(refs)
        ):
            raise ValueError("expected multiple documents or one contiguous remainder")
        ordered = sorted(refs, key=lambda ref: (order[ref[0]], ref[1]))
        body = " ".join(current[k].facts[i].content for k, i in ordered)
        if len(_compact_injection_text(body, ())) > _MAX_INJECTION_ENTRY_CHARS:
            raise ValueError("Atom event too long")
        event = uuid4().hex
        for pos, (key, i) in enumerate(ordered):
            fact = current[key].facts[i]
            rows.append((current[key].uid, fact.atom_id, fact.stamp, event, pos))
    if (
        len(joined) > 20
        or joined != {k for k, _ in used}
        or len(used) != sum(len(current[k].facts) for k in joined)
    ):
        raise ValueError("incomplete coverage or unrelated source")
    return rows


def execute(db, method, args, key, origin, persona, ids, check):
    """A write re-reads the selected facts and grant under BEGIN IMMEDIATE."""
    scope = atom_scope(origin, persona)
    check(db)
    installed = store.installed(db.execute(store.TABLES))
    head = db.execute(store.LATEST, (scope,)).fetchone()[0] if installed else 0
    batch = store.active_batch(db, scope) if installed else 0
    current = _pending(db, ids, scope, origin, persona, installed)
    stamp = _digest([scope, head, [(k, p.version) for k, p in current.items()]])
    expiry = earliest(current)
    if method == "pending":
        return _page(current, stamp, batch, *args), expiry
    if method == "undo":
        if (
            args[0] != stamp
            or not batch
            or type(args[1]) is not int
            or args[1] != batch
        ):
            raise ValueError("stale undo")
        store.undo(db, scope, batch, head + 1)
    else:
        revision, request_id, groups = args
        if type(request_id) is not str or not 1 <= len(request_id) <= 128:
            raise ValueError("request ID")
        request_hash = _digest(request_id)
        fingerprint = _digest([revision, groups])
        if installed:
            done = store.lookup(db, scope, request_hash, fingerprint)
            if done is not None:
                return done
        if stamp != revision:
            raise ValueError("stale review")
        entries = _entries(current, groups)
        if not installed:
            store.install(db)
        store.publish(db, scope, head + 1, request_hash, fingerprint, key, entries)
        if expiry is None or expiry <= time.time():
            raise ValueError("Atom expired during publication")
    check(db)
    return head + 1
