"""Opt-in private-chat views and separately authorized native replacements."""

import asyncio
import json
import re
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from astrbot.api import logger
from astrbot.api.platform import MessageSession, MessageType
from astrbot.api.star import ServiceUnavailableError

from ..storage import organize_replacement
from ..storage.organize_store import OrganizeStore
from . import organize_atoms
from .managers.agentic_recall_types import parse_source_timestamp
from .memory_scope import (
    PLATFORM_SCOPE_PREFIX,
    adapter_access,
    resolve_event_memory_access,
)
from .organize_service import Access, OrganizeService, Source, _digest, _project
from .plugin_recall import _visible
from .utils.formatting import _MAX_INJECTION_ENTRY_CHARS, _memory_injection_content
from .utils.json_utils import safe_json_dict


def _source(doc_id, content, meta, *, replace=False):
    text = _memory_injection_content(content, meta)
    parts = tuple(re.findall(r"[^。！？；\n]*[。！？；\n]|[^。！？；\n]+$", text))
    return Source(
        int(doc_id),
        organize_replacement.document_stamp(content, meta)
        if replace
        else _digest([meta.get("create_time"), meta.get("session_id"), text]),
        parts,
    )


def _scope(key, origin, persona):
    return _digest([key.id, key.created_at, origin, persona])


def _replaceable(meta, origin):
    # Whole-document facts and identities cannot be assigned to arbitrary parts.
    return (
        meta.get("session_id") == origin
        and isinstance(meta.get("create_time"), (int, float))
        and isinstance(meta.get("time_tags") or [], list)
        and all(isinstance(tag, str) for tag in meta.get("time_tags") or ())
        and not meta.get("organize_batch")
        and not any(
            meta.get(k) for k in ("key_facts", "participant_identities", "participants")
        )
    )


def _outputs(plan, live, origin, batch):
    metadata = {row.doc_id: row.metadata for row in live}
    owners = {
        event: list(dict.fromkeys(k for k, _, _ in refs))
        for event, refs in plan.events.items()
    }
    joined = {k for keys in owners.values() if len(keys) > 1 for k in keys}
    if not joined or len(owners) > 20:
        raise ValueError("Expected 1-20 outputs including a cross-document event")
    for event, keys in owners.items():
        text = plan.texts[event]
        if (
            not text.strip()
            or len(text) > _MAX_INJECTION_ENTRY_CHARS
            or not joined.issuperset(keys)
        ):
            raise ValueError("Unsafe event length or unrelated standalone document")
        tags = list(
            dict.fromkeys(
                tag for k in keys for tag in metadata[k].get("time_tags") or ()
            )
        )
        timeline = {}
        for field, bound in (("source_time_start", min), ("source_time_end", max)):
            timestamps = [
                stamp
                for k in keys
                if (stamp := parse_source_timestamp(metadata[k].get(field))) is not None
            ]
            if len(timestamps) == len(keys):
                timeline[field] = bound(timestamps)
        yield (
            text,
            {
                **timeline,
                "status": "organize_staged",
                "organize_batch": batch,
                "consolidated_from": keys,
                "persona_id": metadata[keys[0]]["persona_id"],
                "session_id": origin,
                "adapter_id": origin.partition(":")[0],
                "visibility": "public",
                "disclosed": True,
                "source_session_id": origin,
                "time_tags": tags,
                "create_time": max(metadata[k]["create_time"] for k in keys),
                "importance": max(metadata[k].get("importance", 0.5) for k in keys),
            },
        )


def _validate_sources(db, sources, origin, persona, *, replace=False):
    """Check the selected source versions again under SQLite's write lock."""
    if not sources:
        return
    ids = [s.key for s in sources]
    marks = ",".join("?" for _ in ids)
    rows = db.execute(
        f"SELECT id,text,metadata FROM documents WHERE id IN ({marks})", ids
    ).fetchall()
    current = {}
    for key, text, metadata in rows:
        meta = json.loads(metadata)
        if (
            _visible(meta, origin, persona)
            and meta.get("status", "active") == "active"
            and meta.get("superseded_by") is None
            and meta.get("disclosed", True)
            and not meta.get("atom_types")
        ):
            current[key] = _source(key, text, meta, replace=replace)
    if any(current.get(s.key) != s for s in sources):
        raise ValueError("source snapshot changed")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_atoms'"
    ).fetchone():
        if db.execute(
            f"SELECT 1 FROM memory_atoms WHERE parent_memory_id IN ({marks}) LIMIT 1",
            ids,
        ).fetchone():
            raise ValueError("atom state changed")


def _project_hits(hits, payload, origin, persona):
    """Only format complete groups of exact, already selected injection hits."""
    eligible = {}
    for hit in hits:
        meta = hit["metadata"]
        if (
            _visible(meta, origin, persona)
            and meta.get("status", "active") == "active"
            and meta.get("superseded_by") is None
            and meta.get("disclosed", True)
            and not meta.get("atom_types")
            and not meta.get("retrieved_atom_ids")
            # Rendering an event strips its metadata. Keep the whole affected
            # component native when that would drop facts, identity or time.
            and not any(
                meta.get(field)
                for field in (
                    "key_facts",
                    "participant_identities",
                    "participants",
                    "time_tags",
                )
            )
        ):
            source = _source(hit["id"], hit["content"], meta)
            eligible[source.key] = source
    events, _ = _project(tuple(eligible.values()), payload)
    if not events:
        return hits
    by_doc: dict[int, list] = {}
    for event, refs in events.items():
        for k, _, _ in refs:
            by_doc.setdefault(k, []).append(event)
    emitted = set()
    result = []
    for hit in hits:
        if hit["id"] not in by_doc:
            result.append(hit)
            continue
        for event in by_doc[hit["id"]]:
            if event in emitted:
                continue
            emitted.add(event)
            text = "".join(eligible[k].parts[i] for k, _, i in events[event])
            if len(text) > _MAX_INJECTION_ENTRY_CHARS:
                return hits
            # Avoid copying another fragment's topics, persona summary or date.
            result.append({"content": text, "metadata": {}, "score": hit["score"]})
    return result


class PluginOrganize:
    def __init__(self, plugin: Any, recall: Any):
        self.plugin = plugin
        self.recall = recall
        self._active: dict[tuple[str, str], int] = {}

    async def pending(
        self, *, grant, origin, cursor=None, limit=20, replace=False, atom_events=False
    ):
        return await self._run(
            "pending",
            grant,
            origin,
            cursor,
            limit,
            replace=replace,
            atom_events=atom_events,
        )

    async def candidates(self, source_id, part, *, grant, origin, limit=5):
        return await self._run("candidates", grant, origin, source_id, part, limit)

    async def publish(
        self,
        revision,
        request_id,
        groups,
        *,
        grant,
        origin,
        replace=False,
        atom_events=False,
    ):
        return await self._run(
            "publish",
            grant,
            origin,
            revision,
            request_id,
            groups,
            replace=replace,
            atom_events=atom_events,
        )

    async def undo(
        self, revision, batch, *, grant, origin, replace=False, atom_events=False
    ):
        return await self._run(
            "undo",
            grant,
            origin,
            revision,
            batch,
            replace=replace,
            atom_events=atom_events,
        )

    async def _run(
        self, method, grant, origin, *args, replace=False, atom_events=False
    ):
        plugin = self.plugin
        if plugin._terminating or not plugin.initializer.is_initialized:
            raise ServiceUnavailableError("LivingMemory is not ready")
        api = plugin.page_api.external_handler.get_service()
        if type(replace) is not bool:
            raise ValueError("replace must be a boolean")
        if type(atom_events) is not bool or (atom_events and not replace):
            raise ValueError("atom_events requires explicit replacement")
        write = method in ("publish", "undo")
        key = await api.authorize_organizer(grant, write=write, replace=replace)
        event = self.recall._event(key, origin)
        if MessageSession.from_str(origin).message_type != MessageType.FRIEND_MESSAGE:
            raise PermissionError("private conversations only")
        access = await resolve_event_memory_access(
            plugin.config_manager, plugin.context, event
        )
        persona = access.persona_id
        if (
            not access.allowed
            or not persona
            or key.allowed_personas != [persona]
            or key.allowed_scopes != [origin]
            or not access.scope
            or access.scope.startswith(PLATFORM_SCOPE_PREFIX)
            or (
                replace
                and (
                    access.scope != origin
                    or access.recall_persona_id != persona
                    or access.extra_read_scopes
                )
            )
        ):
            raise PermissionError("unavailable scope")
        engine = api.memory_engine
        with adapter_access(plugin.config_manager, origin.partition(":")[0]):
            rows = await engine.recall_service._get_recent_memory_results(
                201, access.scope, persona, origin=origin
            )
            if not replace and len(rows) > 200:
                raise ValueError("scope exceeds the organization preview limit")
            live = (
                []
                if atom_events
                else await engine.agentic_service._apply_agentic_atom_policy(rows[:200])
            )
        sources = tuple(
            _source(r.doc_id, r.content, r.metadata, replace=replace)
            for r in reversed(live)
            if _visible(r.metadata, origin, persona)
            and r.metadata.get("disclosed", True)
            and not r.metadata.get("retrieved_atom_ids")
            and not r.metadata.get("atom_types")
            and (not replace or _replaceable(r.metadata, origin))
        )
        # A fresh, equally restricted replacement grant can undo after revocation.
        scope = (
            _digest(["replace", origin, persona])
            if replace
            else _scope(key, origin, persona)
        )
        bound = Access(scope, sources, automatic=True, replace=replace)
        path = Path(engine.db_path).resolve().as_uri() + "?mode=rw"

        def run(
            plan=None,
            staged=None,
            batch=None,
            vectors=None,
            *,
            recheck=False,
            reader=None,
        ):
            connection = (
                nullcontext(reader)
                if reader is not None
                else closing(sqlite3.connect(path, uri=True, timeout=1))
            )
            with connection as db:

                def check(*_):
                    row = db.execute(
                        "SELECT scopes,allowed_scopes,allowed_personas FROM external_api_keys "
                        "WHERE id=? AND key_hash=? AND revoked_at IS NULL",
                        (key.id, key.key_hash),
                    ).fetchone()
                    if (
                        plugin._terminating
                        or not row
                        or [json.loads(s) for s in row]
                        != [key.scopes, [origin], [persona]]
                    ):
                        raise PermissionError("revoked organization grant")
                    return bound

                if atom_events:
                    ids = (
                        [r.doc_id for r in reversed(rows[:200])]
                        if engine.atom_enabled
                        else []
                    )
                    return organize_atoms.execute(
                        db, method, args, grant, key, origin, persona, ids, check
                    )

                def validate():
                    check()
                    _validate_sources(db, sources, origin, persona, replace=replace)

                if recheck:
                    validate()
                    return None, False
                store = OrganizeStore(db, before_write=validate)
                service = OrganizeService(store, check, RLock())
                if replace and method == "publish":
                    if plan is None:
                        prepared = service.prepare(grant, origin, *args)
                        if not isinstance(prepared, int):
                            validate()
                        return prepared, False
                    changes = db.total_changes
                    receipt = store.commit(
                        scope,
                        plan.revision,
                        args[1],
                        plan.fingerprint,
                        json.dumps(plan.events),
                        apply=lambda: organize_replacement.activate(
                            db, plan, staged, batch, vectors
                        ),
                    )
                    return receipt, db.total_changes != changes
                if replace and method == "undo":
                    receipt = service.undo(
                        grant,
                        origin,
                        *args,
                        apply=lambda: organize_replacement.restore(
                            db, scope, args[1], vectors
                        ),
                    )
                    return receipt, True
                validate()
                # This connection is private to the request. A replay returns
                # a receipt without inserting a revision, even in a write race.
                changes = db.total_changes
                result = getattr(service, method)(grant, origin, *args)
                return result, db.total_changes != changes

        if replace and write:
            return await self._switch(method, run, event, access, live, atom_events)
        if atom_events:

            async def check_access():
                current = await resolve_event_memory_access(
                    plugin.config_manager, plugin.context, event
                )
                return not plugin._terminating and current == access

            return await organize_atoms.guarded_read(
                engine, path, lambda db: run(reader=db), check_access
            )
        result, changed = await asyncio.to_thread(run)
        if replace:
            return result
        if method in ("publish", "undo") and changed:
            self._active[origin, persona] = key.id
        elif method == "pending" and isinstance(result, dict) and result["batch"]:
            self._active.setdefault((origin, persona), key.id)
        return result

    async def _switch(self, method, run, event, access, live, atom_events=False):
        init = self.plugin.initializer
        engine, validator = init.memory_engine, init.index_validator
        origin = event.unified_msg_origin
        manager = init.consolidation_manager

        async def check_access():
            if access != await resolve_event_memory_access(
                self.plugin.config_manager, self.plugin.context, event
            ):
                raise PermissionError("Memory access changed")

        async with (
            manager._run_lock,
            manager.write_lock,
            validator._maintenance_lock,
            engine.organize_edit_lock,
        ):
            plan = (
                (await asyncio.to_thread(run))[0]
                if method == "publish" and not atom_events
                else None
            )
            if isinstance(plan, int):
                return plan  # A matching receipt never creates a second vector.
            batch = uuid4().hex
            staged = {}
            try:
                if plan:
                    outputs = list(_outputs(plan, live, origin, batch))
                    with adapter_access(
                        self.plugin.config_manager, origin.partition(":")[0]
                    ):
                        for text, meta in outputs:
                            await asyncio.to_thread(run, recheck=True)
                            await check_access()
                            doc_id = await engine.add_memory(
                                text,
                                origin,
                                persona_id=access.persona_id,
                                metadata=meta,
                                atoms=[],
                                preserve_create_time=True,
                            )
                            staged[doc_id] = (text, meta)
                    for persister in init._index_persisters:
                        await persister.flush_now()
                vectors = None if atom_events else validator._get_vector_ids()
                if vectors is None and not atom_events:
                    raise ValueError("Cannot verify organization index")
                await check_access()
                # Never expose an earlier result while the SQLite worker switches rows.
                engine.organize_epoch += 1
                try:
                    task = asyncio.create_task(
                        asyncio.to_thread(run, plan, staged, batch, vectors)
                    )
                    try:
                        result, applied = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        await task
                        raise
                finally:
                    engine.recall_cache.invalidate()
                    engine.organize_epoch += 1
                if applied:
                    staged.clear()
                return result
            finally:
                # SQLite may have already committed even if the caller disappeared.
                for doc_id in staged:
                    try:
                        row = await engine.get_memory(doc_id)
                        meta = safe_json_dict(row["metadata"]) if row else {}
                        if (
                            meta.get("status") == "organize_staged"
                            and meta.get("organize_batch") == batch
                        ):
                            await engine.delete_memory(doc_id)
                    except Exception:
                        logger.warning("Failed to remove inactive organization stage")

    async def project(self, origin, persona, hits):
        key_id = self._active.get((origin, persona))
        if key_id is None:
            return hits
        try:
            api = self.plugin.page_api.external_handler.get_service()
            key = await api.store.get_key(key_id)
            if (
                key is None
                or key.revoked
                or key.scopes != ["plugin:organize"]
                or key.allowed_scopes != [origin]
                or key.allowed_personas != [persona]
            ):
                self._active.pop((origin, persona), None)
                return hits
            rows = await api.memory_engine.db_connection.execute_fetchall(
                "SELECT payload FROM organize_revisions WHERE scope=? ORDER BY revision DESC LIMIT 1",
                (_scope(key, origin, persona),),
            )
            if rows and rows[0][0]:
                return _project_hits(hits, rows[0][0], origin, persona)
        except Exception:
            logger.warning("Organization unavailable, keeping original recall")
        return hits
