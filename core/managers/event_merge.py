"""Opt-in, single-writer maintenance of a private chat in an isolated LM instance.

Only the native consolidation manager calls this module. In particular, holding
a plugin:atom-events grant is NOT permission to write indexed memories.
"""

from __future__ import annotations

import asyncio
import math
from copy import deepcopy
from datetime import datetime
from functools import partial
from pathlib import Path

from astrbot.api import logger

from .. import native_events as events
from .. import organize_atoms as atoms
from ..faiss_async_persist import get_async_persister
from ..memory_scope import adapter_access, adapter_visible, current_adapter_access
from ..validators.index_maintenance import IndexValidator


def _require(engine, origin, persona):
    fields = origin.split(":") if isinstance(origin, str) else []
    if not (
        len(fields) == 3
        and fields[1] == "FriendMessage"
        and all(field and field == field.strip() for field in fields)
        and isinstance(persona, str)
        and persona
        and persona.strip() == persona
        and adapter_visible({"adapter_id": fields[0]})
        and atoms.available(engine)
        and engine.graph_memory_manager is not None
        and engine.db_connection is not None
        and not engine.config.get("rerank_enabled")
        and not engine.hybrid_retriever.rerank_enabled
    ):
        raise PermissionError("Expected private, scoped atom maintenance")


def _inputs(engine, ids, origin, persona):
    _require(engine, origin, persona)
    if (
        type(ids) is not list
        or not 2 <= len(ids) <= 20
        or any(type(i) is not int or not 0 < i < 2**63 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Choose 2-20 distinct event sources")
    return sorted(ids)


async def _persist(engine):
    for store in (engine.faiss_db, engine.graph_vector_db):
        persister = get_async_persister(store.embedding_storage)
        if persister is not None:
            await persister.flush_now()
    ids = IndexValidator._get_ids_from_index(engine.faiss_db.embedding_storage.index)
    if ids is None:
        raise RuntimeError("Cannot verify event index")
    return ids


async def _switch(engine, origin, persona, action):
    # Never expose staged documents before FAISS persistence. Check SQLite
    # ownership once more inside the same transaction that moves the atoms.
    indexed = await _persist(engine)

    def run(db):
        _require(engine, origin, persona)
        engine._event_session.check_host()
        return action(db, indexed)

    async with engine._db_write_lock:
        try:
            return await asyncio.to_thread(
                events.transaction, engine.db_path, run, write=True
            )
        finally:
            engine._invalidate_search_cache()


async def _publish(engine, args, request, fingerprint):
    _, _, _, origin, persona = args

    def prepare(db):
        prior = events.lookup(db, request, fingerprint)
        if prior:
            return prior, []
        events.ensure_fresh(db, request)
        return None, events.plan(db, *args)

    prior, plans = await asyncio.to_thread(events.transaction, engine.db_path, prepare)
    if prior:
        return prior
    staged = []
    try:
        for _, meta in plans:
            meta["dream_event"] = request
            # add_memory(atoms=None) would classify the old sentences anew
            # and reset their TTL. No new atom may exist before the switch.
            key = await engine.add_memory(
                " ".join(meta["key_facts"]),
                session_id=origin,
                persona_id=persona,
                importance=meta["importance"],
                metadata=meta,
                atoms=[],
                preserve_create_time=True,
            )
            record = await engine.get_memory_record(key)
            if not record or not record["doc_id"]:
                raise RuntimeError("Missing indexed event")
            staged.append((key, record["doc_id"]))

        def activate(db, indexed):
            events.check_indexes(db, indexed, args[0] + [k for k, _ in staged])
            return events.activate(db, args, request, fingerprint, staged)

        return await _switch(engine, origin, persona, activate)
    except Exception:
        # A lost receipt after COMMIT must never cause deletion of a live X.
        # A process interruption may leave inactive rows, never active halves.
        def discardable(db):
            if events.lookup(db, request, fingerprint):
                return []
            return [k for k, uid in staged if events.is_stage(db, k, uid, request)]

        remove = await asyncio.to_thread(
            events.transaction, engine.db_path, discardable
        )
        for key in remove:
            await engine.delete_memory(key)
        raise


async def _graph_vectors(engine, keys):
    store = engine.graph_vector_db.document_storage
    return {
        (key, int(doc["id"]))
        for key in keys
        for doc in await store.get_documents(
            metadata_filters={"source_memory_id": key}, limit=None
        )
    }


async def _cleanup(engine, origin, persona, result):
    # This is deliberately outside the ownership transaction. If the process
    # stops here, the atoms are already back and replay only drains the indexes.
    keys = result["ids"]
    check = partial(
        events.retired, origin=origin, persona=persona, batch=result["batch"]
    )
    rows, linked = await asyncio.to_thread(events.transaction, engine.db_path, check)
    expected = {(key, v) for _, key, v in rows if v is not None}
    actual = await _graph_vectors(engine, keys)
    if not actual <= expected or (linked and actual != expected):
        raise ValueError("Unexpected graph vector ownership")
    graph = engine.graph_memory_manager
    if linked:
        if not await graph.batch_delete_memories(keys):
            raise RuntimeError("Graph cleanup deferred")
    elif actual:
        # Prior graph SQL commit succeeded but vector removal was interrupted.
        # Only act on entries still present AND still owned by these exact Xs.
        await graph.graph_vector_retriever.delete_entries_by_ids([v for _, v in actual])
    if await _graph_vectors(engine, keys):
        raise RuntimeError("Graph documents remain")
    vectors = set(keys).intersection(await _persist(engine))
    if vectors:
        await engine.faiss_db.embedding_storage.delete(sorted(vectors))

    def finish(db, indexed):
        gids = IndexValidator._get_ids_from_index(
            engine.graph_vector_db.embedding_storage.index
        )
        if (
            gids is None
            or any(v in gids for _, v in expected)
            or indexed.intersection(keys)
        ):
            raise RuntimeError("Retired event vectors remain")
        return check(db, finish=True)

    return await _switch(engine, origin, persona, finish)


async def _undo(engine, batch, origin, persona):
    def revert(db, indexed):
        return events.undo(db, origin, persona, batch, indexed)

    result = await _switch(engine, origin, persona, revert)
    if not result.get("cleanup_pending"):
        return result
    try:
        return await _cleanup(engine, origin, persona, result)
    except Exception as exc:
        logger.warning(
            f"Event {batch} undone; index cleanup pending ({type(exc).__name__})"
        )
        return result
    finally:
        engine._invalidate_search_cache()


class OfflineEvents:
    """Single-use, scoped host handle. Never registered as a plugin service."""

    def __init__(self, manager, origin, persona, local_embedding):
        self._manager = manager
        self._engine = manager.memory_engine
        self._scope = (origin, persona)
        self._provider = local_embedding
        self._closed = False

    def check_host(self):
        settings = self._manager.config_manager.filtering_settings
        if (
            settings.get("memory_scope_mode") != "session"
            or settings.get("use_persona_filtering", True) is not True
        ):
            raise PermissionError(
                "Offline events require session and persona isolation"
            )
        # Locality is an assertion by the trusted offline host, not inferred
        # from a provider name, model name, endpoint or untrusted plugin key.
        if getattr(self._provider, "livingmemory_offline", None) is not True or any(
            store.embedding_provider is not self._provider
            for store in (self._engine.faiss_db, self._engine.graph_vector_db)
        ):
            raise PermissionError("Offline embedding provider missing or changed")

    def _check(self):
        engine = self._engine
        if (
            self._closed
            or engine._events_stopping
            or current_adapter_access.get() is not None
        ):
            raise PermissionError("Offline maintenance requires a trusted host")
        _require(engine, *self._scope)
        self.check_host()

    async def __aenter__(self):
        self._check()
        engine = self._engine
        if (
            engine._event_session is not None
            or engine._event_rebuilds
            or engine.index_maintenance_status.get("state")
            in ("checking", "rebuilding")
            or engine.graph_memory_manager._rebuild_active
        ):
            raise RuntimeError("Memory maintenance already active")
        engine._event_session = self
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        self._closed = True
        # Stop admission immediately, then let an admitted operation settle
        # before dropping the provider pin or closing the engine's database.
        async with self._manager._run_lock:
            if self._engine._event_session is self:
                self._engine._event_session = None

    async def _run(self, operation):
        manager = self._manager
        async with manager._run_lock, manager.write_lock:
            self._check()
            if self._engine._event_session is not self:
                raise PermissionError("No active offline maintenance session")
            with adapter_access(
                manager.config_manager, self._scope[0].partition(":")[0], write=True
            ):
                task = asyncio.create_task(operation())
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise

    async def preview(self, ids):
        keys = _inputs(self._engine, ids, *self._scope)

        async def read():
            return await asyncio.to_thread(
                events.transaction,
                self._engine.db_path,
                lambda db: events.preview(db, keys, *self._scope),
            )

        return await self._run(read)

    async def dream_preview(
        self, *, now: datetime, startup: bool = False, expected: str | None = None
    ):
        """Check once on an isolated host. Neither a reservation nor a scheduler."""
        if (
            not isinstance(now, datetime)
            or now.utcoffset() is None
            or type(startup) is not bool
            or (expected is not None and type(expected) is not str)
        ):
            raise ValueError(
                "Expected local, timezone-aware time and a valid preview request"
            )

        async def read():
            if now.hour < 3 or (now.hour >= 5 and not startup):
                return {"status": "outside"}
            store = self._manager.conversation_store
            if store is None:
                return {"status": "unknown"}
            origin, persona = self._scope
            first = await store.activity_times(origin)
            as_of = now.timestamp()
            if not first or not all(
                type(t) in (float, int) and math.isfinite(t) and 0 < t <= as_of
                for t in first
            ):
                return {"status": "unknown"}
            if as_of - max(first) < 3 * 3600:
                return {"status": "busy"}

            request_id = "dream-" + now.date().isoformat()

            async def still_idle():
                return (
                    await store.activity_times(origin) == first
                    and self._manager.conversation_store is store
                )

            try:
                page = await atoms.guarded_read(
                    self._engine,
                    Path(self._engine.db_path).resolve().as_uri() + "?mode=ro",
                    lambda db: events.dream_preview(db, origin, persona, request_id),
                    still_idle,
                )
            except PermissionError:
                return {"status": "changed"}
            if page["status"] != "ready":
                return page
            ticket = atoms._digest(
                [origin, persona, request_id, first, page["revision"]]
            )
            if expected is not None and expected != ticket:
                return {"status": "changed"}
            return {**page, "request_id": request_id, "ticket": ticket}

        result = await self._run(read)
        self._check()
        return result

    async def merge(self, ids, revision, request_id, groups):
        keys = _inputs(self._engine, ids, *self._scope)
        if (
            type(request_id) is not str
            or not request_id.strip()
            or len(request_id) > 128
        ):
            raise ValueError("Invalid event request ID")
        args = (keys, revision, deepcopy(groups), *self._scope)
        request = atoms._digest([*self._scope, request_id])
        return await self._run(
            partial(_publish, self._engine, args, request, atoms._digest(args))
        )

    async def undo(self, batch):
        if type(batch) is not int or not 0 < batch < 2**63:
            raise ValueError("Invalid event batch")
        return await self._run(partial(_undo, self._engine, batch, *self._scope))
