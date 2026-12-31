"""Opt-in, single-writer maintenance of a private chat in an isolated LM instance.

Only the native consolidation manager calls this module. In particular, holding
a plugin:atom-events grant is NOT permission to write indexed memories.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event

from astrbot.api import logger

from .. import dreaming
from .. import event_staging as staging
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


async def _switch(engine, origin, persona, action, decision=None):
    # Never expose staged documents before FAISS persistence. Check SQLite
    # ownership once more inside the same transaction that moves the atoms.
    indexed = await _persist(engine)

    def run(db):
        _require(engine, origin, persona)
        engine._event_session.check_host()
        if decision:
            decision.check()
        result = action(db, indexed)
        if decision:
            decision.finish(db)
        return result

    async with engine._db_write_lock:
        try:
            async with decision.quiet() if decision else nullcontext():
                return await asyncio.to_thread(
                    events.transaction, engine.db_path, run, write=True
                )
        finally:
            engine._invalidate_search_cache()


def _graph_ids(engine):
    ids = IndexValidator._get_ids_from_index(
        engine.graph_vector_db.embedding_storage.index
    )
    if ids is None:
        raise RuntimeError("Cannot verify staged graph index")
    return ids


async def _vector(engine, s):
    """Match the graph document by both the reservation and the numeric owner."""
    store = engine.graph_vector_db.document_storage
    key = s["memory_id"]
    docs = await store.get_documents(
        metadata_filters={"dream_stage": s["token"]}, limit=None
    )
    owned = (
        await store.get_documents(
            metadata_filters={"source_memory_id": key}, limit=None
        )
        if key is not None
        else []
    )
    if docs != owned or len(docs) > 1:
        raise ValueError("Ambiguous staged graph owner")
    if not docs:
        return None
    doc = docs[0]
    meta = json.loads(doc["metadata"])
    if (
        not doc["doc_id"]
        or meta.get("source_memory_id") != key
        or meta.get("dream_stage") != s["token"]
        or not adapter_visible(meta)
        or meta.get("adapter_id") != str(meta.get("session_id")).partition(":")[0]
        or atoms.atom_scope(meta.get("session_id"), meta.get("persona_id"))
        != s["scope"]
        or atoms._digest(meta.get("canonical_summary")) != s["body"]
        or doc["text"] != " ".join(meta["canonical_summary"].split())
    ):
        raise ValueError("Changed staged graph document")
    return [int(doc["id"]), doc["doc_id"]]


async def _recover(engine, origin, persona, request=None):
    scope = atoms.atom_scope(origin, persona)
    stages = await asyncio.to_thread(
        events.transaction,
        engine.db_path,
        partial(staging.intents, scope=scope, request=request),
    )
    graph = engine.graph_memory_manager
    for s in stages:
        vector = await _vector(engine, s)
        check = partial(staging.checkpoint, stage=s, extractor=graph.graph_extractor)
        async with engine._db_write_lock:
            saved, present, linked = await asyncio.to_thread(
                events.transaction,
                engine.db_path,
                partial(check, vector=vector),
                write=True,
            )
        key = s["memory_id"]
        if saved and not vector:
            # A numeric id can be reused. Do not remove an unidentified vector.
            if await engine.graph_vector_db.document_storage.get_documents(
                metadata_filters={}, ids=[saved[0]], limit=1
            ) or saved[0] in _graph_ids(engine):
                raise RuntimeError("Unidentified graph vector after interruption")
        if vector:
            if vector[0] in _graph_ids(engine):
                await engine.graph_vector_db.embedding_storage.delete([vector[0]])
            await _persist(engine)
            if vector[0] in _graph_ids(engine):
                raise RuntimeError("Staged graph vector remains")
            await engine.graph_vector_db.document_storage.delete_document_by_doc_id(
                vector[1]
            )
            if await _vector(engine, s):
                raise RuntimeError("Graph document remains")
        if linked:
            await graph.graph_store.delete_memory(key)
            # Never discard the primary identity while any graph rows survive.
            _, present, remaining = await asyncio.to_thread(
                events.transaction, engine.db_path, partial(check, vector=None)
            )
            if remaining:
                raise RuntimeError("Staged graph entries remain")
        if present:
            if not await engine.bm25_retriever.delete_document(key):
                raise RuntimeError("Staged full text deletion failed")
            if await engine.db_connection.execute_fetchall(
                "SELECT 1 FROM livingmemory_memories_fts WHERE doc_id=? LIMIT 1", (key,)
            ):
                raise RuntimeError("Staged full text remains")
            if key in await _persist(engine):
                await engine.faiss_db.embedding_storage.delete([key])
            if key in await _persist(engine):
                raise RuntimeError("Staged main vector remains")
            await engine.faiss_db.document_storage.delete_document_by_doc_id(s["uid"])

        async def complete():
            current = await _vector(engine, s)

            def finish(db, indexed):
                if key in indexed or (saved and saved[0] in _graph_ids(engine)):
                    raise RuntimeError("Staged vectors remain")
                check(db, vector=current, finish=True)

            await _switch(engine, origin, persona, finish)

        await complete()
    return {"status": "recovered" if stages else "clean", "cleared": len(stages)}


async def _publish(engine, args, request, fingerprint, decision=None):
    _, _, _, origin, persona = args
    scope = atoms.atom_scope(origin, persona)
    # Replay must still work if a later disk failure prevents new writes.
    lookup = partial(events.lookup, request=request, fingerprint=fingerprint)
    prior = await asyncio.to_thread(events.transaction, engine.db_path, lookup)
    if prior:
        return prior
    # A process exit during staging must not also lose the source vectors
    # waiting in either FAISS debounce queue. Rebuild is blocked by an intent.
    source_ids = await _persist(engine)

    def prepare(db):
        prior = lookup(db)
        if prior:
            return prior, []
        events.ensure_fresh(db, request)
        try:
            plans = events.plan(db, *args)
        except ValueError:
            if decision:
                raise dreaming.Rejected from None
            raise

        events.check_indexes(db, source_ids, args[0])
        staging.reserve(db, request, scope, plans)
        return None, plans

    async with engine._db_write_lock:
        prior, plans = await asyncio.to_thread(
            events.transaction, engine.db_path, prepare, write=True
        )
    if prior:
        return prior
    staged = []
    try:
        for _, meta in plans:
            # add_memory(atoms=None) would classify the old sentences anew
            # and reset their TTL. No new atom may exist before the switch.
            pin = staging.host.set(engine._event_session)
            try:
                key = await engine.add_memory(
                    " ".join(meta["key_facts"]),
                    session_id=origin,
                    persona_id=persona,
                    importance=meta["importance"],
                    metadata=meta,
                    atoms=[],
                    preserve_create_time=True,
                )
            finally:
                staging.host.reset(pin)
            record = await engine.get_memory_record(key)
            if not record or not record["doc_id"]:
                raise RuntimeError("Missing indexed event")
            staged.append((key, record["doc_id"]))

        intents = partial(staging.intents, scope=scope, request=request)
        rows = await asyncio.to_thread(events.transaction, engine.db_path, intents)
        vectors = {s["token"]: await _vector(engine, s) for s in rows}

        def activate(db, indexed):
            events.check_indexes(db, indexed, args[0] + [k for k, _ in staged])
            proofs = staging.verify(
                db,
                intents(db),
                staged,
                vectors,
                _graph_ids(engine),
                engine.graph_memory_manager.graph_extractor,
            )
            return events.activate(db, args, request, fingerprint, staged, proofs)

        return await _switch(engine, origin, persona, activate, decision)
    except Exception:
        # A committed receipt has already consumed all its reservations.
        try:
            await _recover(engine, origin, persona, request)
        except Exception as exc:
            raise RuntimeError("Event staging cleanup pending; use recover()") from exc
        raise


async def _graph_vectors(engine, keys, origin, persona, proofs):
    store = engine.graph_vector_db.document_storage
    found = set()
    for key in keys:
        docs = await store.get_documents(
            metadata_filters={"source_memory_id": key}, limit=None
        )
        for doc in docs:
            meta = json.loads(doc["metadata"])
            gid = int(doc["id"])
            if (
                not doc["doc_id"]
                or meta.get("session_id") != origin
                or meta.get("persona_id") != persona
                or not adapter_visible(meta)
                or (
                    proofs is not None
                    and [key, gid, doc["doc_id"], meta.get("dream_stage")] not in proofs
                )
            ):
                raise ValueError("Changed retired graph document")
            found.add((key, gid))
    return found


async def _cleanup(engine, origin, persona, result):
    # This is deliberately outside the ownership transaction. If the process
    # stops here, the atoms are already back and replay only drains the indexes.
    keys = result["ids"]
    check = partial(
        events.retired, origin=origin, persona=persona, batch=result["batch"]
    )
    rows, linked, proofs = await asyncio.to_thread(
        events.transaction, engine.db_path, check
    )
    expected = {(key, v) for _, key, v in rows if v is not None}
    if proofs is not None and {(key, v) for key, v, _, _ in proofs} != expected:
        raise ValueError("Changed retired graph links")
    actual = await _graph_vectors(engine, keys, origin, persona, proofs)
    if not actual <= expected or (linked and actual != expected):
        raise ValueError("Unexpected graph vector ownership")
    graph = engine.graph_memory_manager
    # Flush removal while graph documents still prove which IDs are ours.
    # After an interrupted SQL cleanup the next undo can replay safely.
    live_ids = _graph_ids(engine)
    remove = sorted(v for _, v in actual if v in live_ids)
    if remove:
        await engine.graph_vector_db.embedding_storage.delete(remove)
    await _persist(engine)
    if any(v in _graph_ids(engine) for _, v in expected):
        raise RuntimeError("Graph vector cleanup deferred")
    if linked:
        if not await graph.batch_delete_memories(keys):
            raise RuntimeError("Graph cleanup deferred")
    elif actual:
        # Prior graph SQL commit succeeded but vector removal was interrupted.
        # Only act on entries still present AND still owned by these exact Xs.
        await graph.graph_vector_retriever.delete_entries_by_ids([v for _, v in actual])
    if await _graph_vectors(engine, keys, origin, persona, proofs):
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


class _Decision:
    """One exclusive-host review. No locks are held while waiting for the planner."""

    def __init__(self, api, page, clock, startup, planner):
        self.api = api
        self.planner = planner
        self.page = page
        self.clock = clock
        self.startup = startup
        self.scope = atoms.atom_scope(*api._scope)
        self.store = api._manager.conversation_store
        self.ids = [item["id"] for item in page["items"]]
        self.cancelled = Event()

    def check(self):
        api = self.api
        now = self.clock()
        if (
            self.cancelled.is_set()
            or getattr(self.planner, "livingmemory_offline", None) is not True
            or api._closed
            or api._engine._events_stopping
            or api._engine._event_session is not api
            or api._manager.conversation_store is not self.store
            or now.utcoffset() is None
            or "dream-" + now.date().isoformat() != self.page["request_id"]
            or now.hour < 3
            or (now.hour >= 5 and not self.startup)
            or now.timestamp() - max(self.page["activity"].clocks) < 3 * 3600
        ):
            raise dreaming.Changed
        api.check_host()
        _require(api._engine, *api._scope)

    @asynccontextmanager
    async def quiet(self):
        async with self.store.hold_activity(self.api._scope[0]) as activity:
            if activity != self.page["activity"]:
                raise dreaming.Changed
            self.check()
            yield

    def finish(self, db):
        dreaming.finish(db, self.scope, self.page)
        self.check()

    async def record(self, *, claim):
        def write(db):
            self.check()
            _, revision = events.selection(db, self.ids, *self.api._scope)
            if revision != self.page["revision"]:
                raise dreaming.Changed
            if claim:
                if events.pending(db):
                    return "maintenance"
                return dreaming.claim(
                    db, self.scope, self.page["request_id"], self.page["ticket"]
                )
            self.finish(db)

        engine = self.api._engine
        async with engine._db_write_lock, self.quiet():
            return await asyncio.to_thread(
                events.transaction, engine.db_path, write, write=True
            )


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

    async def _run(self, operation, *, decision=None):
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
                    if decision:
                        decision.cancelled.set()
                    # Repeated caller cancellation must not unwind a quiet
                    # fence while its SQLite worker is still committing.
                    while not task.cancelled():
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            continue
                        except dreaming.Changed:
                            pass
                        break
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
        return await self._page(now, startup, expected, automatic=False)

    async def _page(self, now, startup, expected, *, automatic):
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
            if (
                not first
                or type(first.generation) is not int
                or first.generation <= 0
                or not all(
                    type(t) in (float, int) and math.isfinite(t) and 0 < t <= as_of
                    for t in first.clocks
                )
            ):
                return {"status": "unknown"}
            if as_of - max(first.clocks) < 3 * 3600:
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
                    lambda db: events.dream_preview(
                        db,
                        origin,
                        persona,
                        request_id,
                        automatic=automatic,
                        confirming=expected is not None,
                    ),
                    still_idle,
                )
            except PermissionError:
                return {"status": "changed"}
            if page["status"] != "ready":
                return page
            identity = [origin, persona, request_id, first, page["revision"]]
            if automatic:
                page["activity"] = first
                identity.append(page["reviewed"])
            ticket = atoms._digest(identity)
            if expected is not None and expected != ticket:
                return {"status": "changed"}
            return {**page, "request_id": request_id, "ticket": ticket}

        result = await self._run(read)
        self._check()
        return result

    async def dream_once(
        self, planner: Callable[[str], Awaitable[str]], *, clock, startup=False
    ):
        """Consult one trusted local planner at most once per scope and local day."""
        if getattr(planner, "livingmemory_offline", None) is not True or not callable(
            planner
        ):
            raise PermissionError("Expected an explicitly offline decision provider")
        page = await self._page(clock(), startup, None, automatic=True)
        if page["status"] != "ready":
            return page
        decision = _Decision(self, page, clock, startup, planner)
        payload = dreaming.prompt(page)
        # A single event-loop owner per engine. Reserve before awaiting the
        # daily claim, even when a previous handle was closed across midnight.
        flights = vars(self._engine).setdefault("_dream_planners", {})
        scope = decision.scope
        if scope in flights:
            return {"status": "inflight"}
        reservation = object()
        flights[scope] = reservation
        task = None

        def release(future):
            if flights.get(scope) is (reservation if future is None else future):
                del flights[scope]
            if future is not None and not future.cancelled():
                future.exception()

        try:
            prior = await self._run(
                partial(decision.record, claim=True), decision=decision
            )
            if prior:
                return {"status": prior}
            self._check()
            decision.check()
            # A provider may catch cancellation and return a late decision.
            # Wait for readiness separately so that it cannot suppress ours.
            task = asyncio.ensure_future(planner(payload))
            flights[scope] = task  # Keep a strong reference until actual completion.
            try:
                done, _ = await asyncio.wait({task}, timeout=60)
                if not done:
                    return {"status": "timeout"}
                raw = task.result()
            except asyncio.TimeoutError:
                return {"status": "timeout"}
            self._check()
            decision.check()
            checked = await self._page(clock(), startup, page["ticket"], automatic=True)
            if checked["status"] != "ready":
                return checked
            try:
                groups = dreaming.compile_groups(page, raw)
            except (ValueError, RecursionError):
                return {"status": "rejected"}
            if not groups:
                await self._run(
                    partial(decision.record, claim=False), decision=decision
                )
                return {"status": "kept"}
            args = (decision.ids, page["revision"], groups, *self._scope)
            request = atoms._digest([*self._scope, page["request_id"]])
            action = partial(
                _publish, self._engine, args, request, atoms._digest(args), decision
            )
            receipt = await self._run(action, decision=decision)
            return {"status": "merged", "receipt": receipt}
        except dreaming.Changed:
            return {"status": "changed"}
        except dreaming.Rejected:
            return {"status": "rejected"}
        finally:
            if task is None or task.done():
                release(task)
            else:
                # Timeout/cancellation rejects the answer. It cannot prove
                # local completion, much less that a remote service stopped.
                task.add_done_callback(release)
                task.cancel()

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

    async def recover(self):
        """Resume verified pre-commit cleanup in this handle's scope only."""
        return await self._run(partial(_recover, self._engine, *self._scope))

    async def undo(self, batch):
        if type(batch) is not int or not 0 < batch < 2**63:
            raise ValueError("Invalid event batch")
        return await self._run(partial(_undo, self._engine, batch, *self._scope))
