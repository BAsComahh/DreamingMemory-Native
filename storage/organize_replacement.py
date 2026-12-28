"""Switch indexed documents inside the same transaction as their receipt."""

import json
from hashlib import sha256


def _install(db):
    # Use the stable document UUID. SQLite may reuse a deleted integer row ID.
    db.execute(
        """CREATE TABLE IF NOT EXISTS organize_members (
            uid TEXT PRIMARY KEY, scope TEXT NOT NULL, revision INTEGER NOT NULL,
            original INTEGER NOT NULL, stamp TEXT NOT NULL)"""
    )
    # Other writers can hold an older snapshot, including during bulk updates.
    # Undo releases the original UUIDs *inside* its transaction before switching.
    db.execute(
        """CREATE TRIGGER IF NOT EXISTS organize_no_restore
        BEFORE UPDATE OF metadata, text ON documents
        WHEN EXISTS (SELECT 1 FROM organize_members WHERE uid=OLD.doc_id)
          AND (NEW.text IS NOT OLD.text OR
               json_extract(NEW.metadata,'$.organize_batch') IS NOT
               json_extract(OLD.metadata,'$.organize_batch') OR
               (coalesce(json_extract(NEW.metadata,'$.status'),'active')='active'
                AND json_extract(OLD.metadata,'$.status')!='active'))
        BEGIN SELECT RAISE(ABORT,'Use organization undo'); END"""
    )
    # A deletion or retirement of a source must also retire its derivatives.
    for name, operation in (("delete", "DELETE"), ("retire", "UPDATE OF metadata")):
        condition = (
            ""
            if name == "delete"
            else (
                "AND (json_extract(NEW.metadata,'$.status') IS NOT 'organized' OR "
                "coalesce(json_extract(NEW.metadata,'$.visibility'),'public')!='public' OR "
                "json_extract(NEW.metadata,'$.disclosed') IS 0 OR "
                "json_extract(NEW.metadata,'$.superseded_by') IS NOT NULL)"
            )
        )
        db.execute(
            f"""CREATE TRIGGER IF NOT EXISTS organize_on_{name}
            AFTER {operation} ON documents
            WHEN EXISTS (SELECT 1 FROM organize_members WHERE uid=OLD.doc_id AND original=1)
            {condition}
            BEGIN
                UPDATE documents SET metadata=json_set(metadata,'$.status','organize_retired')
                WHERE doc_id IN (
                    SELECT e.uid FROM organize_members s JOIN organize_members e
                    ON s.scope=e.scope AND s.revision=e.revision
                    WHERE s.uid=OLD.doc_id AND e.original=0
                ) AND json_extract(metadata,'$.status')='active'
                  AND OLD.id IN (SELECT value FROM json_each(metadata,'$.consolidated_from'));
            END"""
        )


def document_stamp(text, meta):
    # Access accounting and ordinary importance decay do not change ownership.
    stable = {
        k: v
        for k, v in meta.items()
        if k not in ("access_count", "last_access_time", "importance")
    }
    return sha256(json.dumps([text, stable], sort_keys=True).encode()).hexdigest()


def _indexed(db, ids, vectors):
    if not ids or not ids.issubset(vectors):
        raise ValueError("Missing organization vector")
    for key in ids:
        if not db.execute(
            "SELECT 1 FROM livingmemory_memories_fts WHERE doc_id=?", (key,)
        ).fetchone():
            raise ValueError("Missing organization text index")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_atoms'"
    ).fetchone():
        marks = ",".join("?" for _ in ids)
        if db.execute(
            f"SELECT 1 FROM memory_atoms WHERE parent_memory_id IN ({marks}) LIMIT 1",
            tuple(ids),
        ).fetchone():
            raise ValueError("Organization member is now atomized")


def activate(db, plan, staged, batch, vectors):
    """Every old and new row must still be the one prepared for this switch."""
    _install(db)
    sources = {k for refs in plan.events.values() for k, _, _ in refs}
    if len(staged) != len(plan.events) or sources.intersection(staged):
        raise ValueError("Incomplete organization stage")
    _indexed(db, sources | set(staged), vectors)
    for key in sources | set(staged):
        row = db.execute(
            "SELECT doc_id,text,metadata FROM documents WHERE id=?", (key,)
        ).fetchone()
        if not row:
            raise ValueError("Missing organization document")
        uid, text, raw = row
        meta = json.loads(raw)
        if key in staged:
            expected_text, fields = staged[key]
            if (
                text != expected_text
                or any(meta.get(k) != value for k, value in fields.items())
                or meta.get("superseded_by") is not None
                or meta.get("atom_types")
                or meta.get("organize_batch") != batch
                or meta.get("status") != "organize_staged"
            ):
                raise ValueError("Changed staged document")
            meta["status"] = "active"
        else:
            if meta.get("organize_batch") or meta.get("status", "active") != "active":
                raise ValueError("Source already organized")
            meta.update(status="organized", organize_batch=batch)
        db.execute(
            "UPDATE documents SET metadata=? WHERE id=?",
            (json.dumps(meta, ensure_ascii=False), key),
        )
        db.execute(
            "INSERT INTO organize_members VALUES (?,?,?,?,?)",
            (
                uid,
                plan.scope,
                plan.revision + 1,
                key in sources,
                document_stamp(text, meta),
            ),
        )


def restore(db, scope, revision, vectors):
    rows = db.execute(
        """SELECT m.original,m.stamp,d.id,d.text,d.metadata
           FROM organize_members m LEFT JOIN documents d ON d.doc_id=m.uid
           WHERE m.scope=? AND m.revision=?""",
        (scope, revision),
    ).fetchall()
    if not rows or any(
        key is None or document_stamp(text, json.loads(raw)) != stamp
        for _, stamp, key, text, raw in rows
    ):
        raise ValueError("Organization members changed, cannot undo")
    _indexed(db, {key for old, _, key, _, _ in rows if old}, vectors)
    db.execute(
        "DELETE FROM organize_members WHERE scope=? AND revision=? AND original=1",
        (scope, revision),
    )
    for old, _, key, _, raw in rows:
        meta = json.loads(raw)
        if old:
            meta.pop("organize_batch")
            meta["status"] = "active"
        else:
            meta["status"] = "organize_retired"
        db.execute(
            "UPDATE documents SET metadata=? WHERE id=?",
            (json.dumps(meta, ensure_ascii=False), key),
        )
