"""Page edits must serialize with native replacement, in either order."""

import asyncio

import pytest

from tests import test_organize_replacement as replacement
from tests.test_page_api import _qp
from tests.test_plugin_organize import injected

service = replacement.service
session = replacement.session


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_first", [True, False])
async def test_page_edit_and_replacement_cannot_both_commit(
    session, monkeypatch, edit_first
):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    a, b, request = await replacement.pair(session)
    started, queued = asyncio.Event(), asyncio.Event()
    lock = engine.organize_edit_lock
    acquire = lock.acquire

    async def observe_waiter():
        if lock.locked():
            queued.set()
        return await acquire()

    # Pause after the edit reads the old metadata, or while publish stages
    # its first output. Resume only when the other operation queues on the lock.
    operation = "get_memory_source" if edit_first else "add_memory"
    original = getattr(engine, operation)

    async def pause(*args, **kwargs):
        started.set()
        await queued.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(lock, "acquire", observe_waiter)
    monkeypatch.setattr(engine, operation, pause)

    async def edit():
        if not edit_first:
            await started.wait()
        with _qp(get_json={"memory_id": a, "field": "content", "value": "tea east。"}):
            return await plugin.page_api.update_memory()

    async def publish():
        if edit_first:
            await started.wait()
            with pytest.raises(ValueError, match="source snapshot changed"):
                await api.publish(*request, **opts)
        else:
            await api.publish(*request, **opts)

    result, _ = await asyncio.wait_for(asyncio.gather(edit(), publish()), timeout=10)
    assert not lock.locked()
    text = await injected(plugin)
    assert "tea south。" in text
    if edit_first:
        assert result["status"] == "ok"
        assert (await api.pending(**opts))["batch"] == 0
        assert await engine.get_memory_record(a) is None
        assert "tea east。" in text and "tea north。" not in text
    else:
        assert result["status"] == "error"
        assert (await api.pending(**opts))["batch"] == 1
        assert "tea north。tea south。" in text and "tea east。" not in text
