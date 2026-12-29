"""Revocable, session-bound atom organization for background plugins."""

import asyncio
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from threading import Event
from typing import Any

from astrbot.api.star import ServiceUnavailableError

from . import organize_atoms
from .memory_scope import adapter_access, resolve_event_memory_access


class PluginOrganize:
    def __init__(self, plugin: Any, recall: Any):
        self.plugin = plugin
        self.recall = recall
        self._operations: set[asyncio.Task] = set()

    async def shutdown(self):
        # The host has set _terminating. Drain owned workers before closing SQLite.
        if self._operations:
            await asyncio.gather(*tuple(self._operations), return_exceptions=True)

    async def pending(self, *, grant, origin, cursor=None, limit=20):
        return await self._run("pending", grant, origin, cursor, limit)

    async def publish(self, revision, request_id, groups, *, grant, origin):
        return await self._run("publish", grant, origin, revision, request_id, groups)

    async def undo(self, revision, batch, *, grant, origin):
        return await self._run("undo", grant, origin, revision, batch)

    async def _run(self, method, grant, origin, *args):
        if self.plugin._terminating or not self.plugin.initializer.is_initialized:
            raise ServiceUnavailableError("LivingMemory is not ready")
        cancelled = Event()
        task = asyncio.create_task(
            self._granted(method, grant, origin, deepcopy(args), cancelled)
        )
        self._operations.add(task)
        task.add_done_callback(self._operations.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            raise

    async def _granted(self, method, grant, origin, args, cancelled):
        plugin = self.plugin
        api = plugin.page_api.external_handler.get_service()
        key = await api.authorize_organizer(grant, write=method != "pending")
        event = self.recall._event(key, origin)

        async def policy():
            return await resolve_event_memory_access(
                plugin.config_manager, plugin.context, event
            )

        access = await policy()
        persona = access.persona_id
        if not (
            access.allowed
            and persona
            and access.recall_persona_id == persona
            and key.allowed_personas == [persona]
            and access.scope == origin
            and not access.extra_read_scopes
        ):
            raise PermissionError("Expected one private session and one persona")

        engine = api.memory_engine
        ids = []
        if organize_atoms.available(engine):
            with adapter_access(plugin.config_manager, origin.partition(":")[0]):
                rows = await engine.recall_service._get_recent_memory_results(
                    200, origin, persona, origin=origin
                )
                ids = [row.doc_id for row in reversed(rows[:200])]

        async def check_access():
            return (
                await policy() == access
                and not plugin._terminating
                and not cancelled.is_set()
            )

        def check(db):
            row = db.execute(
                "SELECT scopes,allowed_scopes,allowed_personas FROM external_api_keys "
                "WHERE id=? AND created_at=? AND key_hash=? AND revoked_at IS NULL",
                (key.id, key.created_at, key.key_hash),
            ).fetchone()
            if (
                plugin._terminating
                or cancelled.is_set()
                or not row
                or [json.loads(s) for s in row] != [key.scopes, [origin], [persona]]
                or (method == "publish" and not organize_atoms.available(engine))
            ):
                raise PermissionError("Atom grant or availability changed")

        def run(db):
            return organize_atoms.execute(
                db, method, args, key, origin, persona, ids, check
            )

        path = Path(engine.db_path).resolve().as_uri()
        if method == "pending":
            return await organize_atoms.guarded_read(
                engine, path + "?mode=ro", run, check_access
            )

        def write():
            with (
                closing(sqlite3.connect(path + "?mode=rw", uri=True, timeout=1)) as db,
                db,
            ):
                db.execute("BEGIN IMMEDIATE")
                return run(db)

        if not await check_access():
            raise PermissionError("Memory access changed")
        return await asyncio.to_thread(write)
