"""Durable ownership for an offline event BEFORE it has a merge receipt.

The SQL insert trigger binds the host's actual (integer id, UUID) even when
add_memory never returns. Only the exclusive, trusted offline handle can drain
an intent. Never infer ownership from a numeric vector id or an orphan tag.
"""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from . import native_events as events
from . import organize_atoms as atoms

# A graph insert has several awaits between the primary write and embedding.
# Keep the authorization task-local and check the actual provider at dispatch.
host: ContextVar[Any] = ContextVar("livingmemory_event_host", default=None)


def reserve(db, request, scope, plans):
    if events.pending(db):
        raise ValueError("Unfinished event staging; recover its owning scope first")
    db.execute("""CREATE TABLE IF NOT EXISTS livingmemory_event_stages(
        token TEXT PRIMARY KEY, scope TEXT NOT NULL, request TEXT NOT NULL,
        body TEXT NOT NULL, memory_id INTEGER UNIQUE, uid TEXT UNIQUE, cleanup TEXT)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS livingmemory_bind_stage
        AFTER INSERT ON documents
        WHEN json_valid(NEW.metadata) AND json_type(NEW.metadata,'$.dream_stage') IS NOT NULL
        BEGIN
          UPDATE livingmemory_event_stages SET memory_id=NEW.id, uid=NEW.doc_id
          WHERE token=json_extract(NEW.metadata,'$.dream_stage')
            AND request=json_extract(NEW.metadata,'$.dream_event')
            AND memory_id IS NULL AND uid IS NULL;
          SELECT CASE WHEN changes() <> 1 THEN RAISE(ABORT,'Unreserved event stage') END;
        END""")
    for _, meta in plans:
        meta.update(dream_event=request, dream_stage=uuid4().hex)
        db.execute(
            "INSERT INTO livingmemory_event_stages(token,scope,request,body) VALUES(?,?,?,?)",
            (
                meta["dream_stage"],
                scope,
                request,
                atoms._digest(" ".join(meta["key_facts"])),
            ),
        )


def intents(db, scope, request=None):
    if not events.pending(db, scope):
        return []
    return [
        dict(r)
        for r in db.execute(
            "SELECT * FROM livingmemory_event_stages WHERE scope=? AND (? IS NULL OR request=?) ORDER BY rowid",
            (scope, request, request),
        )
    ]


def _inspect(db, stage, extractor, *, activating=False):
    """Check ownership and reproduce graph keys from this exact staged document."""
    key, uid, request = stage["memory_id"], stage["uid"], stage["request"]
    if (
        events._exists(db)
        and db.execute(
            "SELECT 1 FROM livingmemory_event_merges WHERE request=?", (request,)
        ).fetchone()
    ):
        raise ValueError("Committed event cannot be discarded")
    rows = db.execute(
        "SELECT id,doc_id,text,metadata FROM documents WHERE id=? OR doc_id=? "
        "OR json_extract(metadata,'$.dream_stage')=?",
        (key, uid, stage["token"]),
    ).fetchall()
    if key is None:
        if rows or uid is not None:
            raise ValueError("Unbound event stage")
        return [], []
    if db.execute(
        "SELECT 1 FROM memory_atoms WHERE parent_memory_id=?", (key,)
    ).fetchone():
        raise ValueError("Staged document acquired atoms")
    entries = [
        list(r)
        for r in db.execute(
            "SELECT id,vector_doc_id,entry_key,session_id,persona_id FROM graph_entries "
            "WHERE source_memory_id=? ORDER BY id",
            (key,),
        )
    ]
    edges = db.execute(
        "SELECT count(*) FROM graph_edges WHERE source_memory_id=?", (key,)
    ).fetchone()[0]
    if not rows:
        if entries or edges:
            raise ValueError("Graph data without a staged owner")
        return [], []
    if len(rows) != 1 or tuple(rows[0][:2]) != (key, uid):
        raise ValueError("Changed staged document identity")
    text, raw = rows[0][2:]
    meta = json.loads(raw)
    origin, persona = meta.get("session_id"), meta.get("persona_id")
    if (
        not uid
        or not events.is_stage(db, key, uid, request)
        or meta.get("dream_stage") != stage["token"]
        or stage["scope"] != atoms.atom_scope(origin, persona)
        or meta.get("source_session_id") != origin
        or meta.get("adapter_id") != origin.partition(":")[0]
        or not events.adapter_visible(meta)
        or stage["body"] != atoms._digest(text)
        or " ".join(meta["key_facts"]) != text
    ):
        raise ValueError("Changed event staging ownership")
    graph = extractor.extract(key, text, meta, [])
    expected = [[e.entry_key, origin, persona] for e in graph.entries]
    if (entries or edges) and (
        [r[2:] for r in entries] != expected or edges != len(graph.edges)
    ):
        raise ValueError("Unexpected event graph entries")
    if activating:
        _verify_links(db, key, graph)
    return [[r[0], r[1]] for r in entries], rows


def _verify_links(db, key, graph):
    """Require the extracted nodes and edges, not only a matching row count."""
    expected = set()
    for entry in graph.entries:
        edge = None
        if entry.entry_type == "edge":
            source, target = entry.node_keys
            edge = f"{source}|{entry.relation_type}|{target}|{key}"
        for node in entry.node_keys:
            expected.add((entry.entry_key, entry.content, node, edge))
    actual = {
        tuple(row)
        for row in db.execute(
            "SELECT e.entry_key,e.content,n.node_key,g.edge_key FROM graph_entries e "
            "LEFT JOIN graph_entry_nodes l ON l.entry_id=e.id "
            "LEFT JOIN graph_nodes n ON n.id=l.node_id "
            "LEFT JOIN graph_edges g ON g.id=e.edge_id "
            "WHERE e.source_memory_id=?",
            (key,),
        )
    }
    if actual != expected:
        raise ValueError("Missing or changed event graph node links")


def verify(db, stages, staged, vectors, graph_ids, extractor):
    if not stages or [(s["memory_id"], s["uid"]) for s in stages] != staged:
        raise ValueError("Missing event staging reservation")
    proofs = []
    for s in stages:
        entries, docs = _inspect(db, s, extractor, activating=True)
        vector = vectors[s["token"]]
        if not entries or not docs or not vector or vector[0] not in graph_ids:
            raise ValueError("Missing staged event graph")
        if [r[1] for r in entries] != [vector[0]] + [None] * (len(entries) - 1):
            raise ValueError("Missing or changed event graph link")
        _unique_link(db, s, vector)
        proofs.append([s["memory_id"], *vector, s["token"]])
        if any(
            not db.execute(
                "SELECT 1 FROM livingmemory_graph_entries_fts WHERE entry_id=?", (i,)
            ).fetchone()
            for i, _ in entries
        ):
            raise ValueError("Missing event graph search entry")
        db.execute("DELETE FROM livingmemory_event_stages WHERE token=?", (s["token"],))
    return proofs


def _unique_link(db, s, vector):
    if (
        vector
        and db.execute(
            "SELECT 1 FROM graph_entries WHERE vector_doc_id=? AND source_memory_id<>?",
            (vector[0], s["memory_id"]),
        ).fetchone()
    ):
        raise ValueError("Shared staged graph vector")


def checkpoint(db, stage, vector, extractor, *, finish=False):
    """Persist entry IDs and vector identity before any destructive cleanup."""
    s = db.execute(
        "SELECT * FROM livingmemory_event_stages WHERE token=?", (stage["token"],)
    ).fetchone()
    if not s or any(s[k] != stage[k] for k in stage if k != "cleanup"):
        raise ValueError("Staging reservation changed")
    entries, docs = _inspect(db, s, extractor)
    saved = json.loads(s["cleanup"]) if s["cleanup"] else None
    if saved is None:
        if finish or (vector and not docs):
            raise ValueError("No verified staging owner")
        if any(v is not None and (not vector or v != vector[0]) for _, v in entries):
            raise ValueError("Unverified graph link")
        saved = {"entries": entries, "vector": vector}
        db.execute(
            "UPDATE livingmemory_event_stages SET cleanup=? WHERE token=?",
            (json.dumps(saved), s["token"]),
        )
    if (entries and entries != saved["entries"]) or (
        vector and vector != saved["vector"]
    ):
        raise ValueError("Changed cleanup target")
    _unique_link(db, s, saved["vector"])
    if finish:
        if (
            docs
            or entries
            or vector
            or db.execute(
                "SELECT 1 FROM livingmemory_memories_fts WHERE doc_id=?",
                (s["memory_id"],),
            ).fetchone()
            or any(
                db.execute(
                    "SELECT 1 FROM livingmemory_graph_entries_fts WHERE entry_id=?",
                    (i,),
                ).fetchone()
                for i, _ in saved["entries"]
            )
        ):
            raise RuntimeError("Staged event data remains")
        db.execute("DELETE FROM livingmemory_event_stages WHERE token=?", (s["token"],))
    return saved["vector"], bool(docs), bool(entries)
