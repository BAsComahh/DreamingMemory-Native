"""Each page and each receipt keeps the same meaning under concurrency."""

import asyncio
import threading

import pytest
from astrbot_plugin_livingmemory.core.memory_scope import GLOBAL_MEMORY_SCOPE
from astrbot_plugin_livingmemory.core.organize_service import OrganizeService

from tests import test_plugin_recall
from tests.test_plugin_organize import injected
from tests.test_plugin_recall import ORIGIN, create_grant

service = test_plugin_recall.service


async def _paired_grants(plugin):
    api = await plugin.context.service.require(
        "lxfight/astrbot_plugin_livingmemory", "memory-organize", timeout=0
    )
    opts = {"mode": "organize", "allowed_scopes": [ORIGIN], "allowed_personas": ["tea"]}
    grants = [
        {
            "origin": ORIGIN,
            "grant": (await create_grant(plugin, name=name, **opts))["token"],
        }
        for name in ("first", "second")
    ]
    docs = [
        await plugin.initializer.memory_engine.add_memory(
            text,
            GLOBAL_MEMORY_SCOPE,
            persona_id="tea",
            metadata={"source_session_id": ORIGIN},
        )
        for text in ("tea jasmine。", "tea oolong。")
    ]
    return api, grants, [[key, 0] for key in docs]


@pytest.mark.asyncio
async def test_replaying_receipt_does_not_replace_another_active_grant(service):
    plugin, _ = service
    api, (first, second), refs = await _paired_grants(plugin)
    revision = (await api.pending(**first))["revision"]
    batch = await api.publish(revision, "a", [[None, refs]], **first)
    assert (await injected(plugin)).count("记忆 #") == 1
    split = [["standalone", [ref]] for ref in refs]
    await api.publish((await api.pending(**second))["revision"], "b", split, **second)
    current = await injected(plugin)
    assert current.count("记忆 #") == 2
    assert await api.publish(revision, "a", [[None, refs]], **first) == batch
    assert await injected(plugin) == current


@pytest.mark.asyncio
async def test_pending_batch_belongs_to_the_same_snapshot(service, monkeypatch):
    plugin, _ = service
    api, (first, _), refs = await _paired_grants(plugin)
    before = await api.pending(**first)
    ready, release = threading.Event(), threading.Event()
    pending = OrganizeService.pending

    def delayed(*args, **kwargs):
        page = pending(*args, **kwargs)
        ready.set()
        assert release.wait(10)
        return page

    with monkeypatch.context() as patch:
        patch.setattr(OrganizeService, "pending", delayed)
        reading = asyncio.create_task(api.pending(**first))
        try:
            assert await asyncio.to_thread(ready.wait, 5)
            await api.publish(before["revision"], "a", [[None, refs]], **first)
        finally:
            release.set()
        assert await reading == before
    after = await api.pending(**first)
    assert after["batch"] == 1 and after["items"] == []
