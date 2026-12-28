"""A real replacement must fence tool responses, including late source reads."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from astrbot_plugin_livingmemory.core.tools.memory_agentic_search_tool import (
    AgenticMemorySearchTool,
)
from astrbot_plugin_livingmemory.core.tools.memory_forget_tool import MemoryForgetTool
from astrbot_plugin_livingmemory.core.tools.memory_read_tool import MemoryReadTool
from astrbot_plugin_livingmemory.core.tools.memory_search_tool import MemorySearchTool
from tests import test_organize_replacement, test_plugin_recall
from tests.test_plugin_blackbox import _Event
from tests.test_plugin_recall import ORIGIN

service = test_plugin_recall.service
session = test_organize_replacement.session


def _tool(cls, plugin):
    return cls(
        context=plugin.context,
        config_manager=plugin.config_manager,
        memory_engine=plugin.initializer.memory_engine,
    )


def _context():
    event = _Event(ORIGIN)
    event.sender_id = "alice"
    event.is_admin = lambda: True
    return SimpleNamespace(context=SimpleNamespace(event=event))


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["search", "agentic", "read", "plugin"])
async def test_publish_during_last_await_discards_old_response(
    session, service, monkeypatch, route
):
    plugin, api, add, _, opts = session
    engine = plugin.initializer.memory_engine
    a = await engine.add_memory(
        "tea north。",
        ORIGIN,
        persona_id="tea",
        atoms=[],
        metadata={"source_session_id": ORIGIN},
        source_messages=[{"role": "user", "content": "old source"}],
    )
    b = await add("tea south。")
    rev = (await api.pending(**opts))["revision"]
    target, method = engine, "get_memory_source"
    if route == "plugin":
        target = plugin.page_api.external_handler.get_service()
        method = "touch_plugin_grant"
        key = await test_organize_replacement.grant(plugin, "reader", mode="background")
        call = service[1].resolve([a, b], grant=key["token"], origin=ORIGIN)
    elif route == "read":
        method = "_update_access_times_internal"
        call = _tool(MemoryReadTool, plugin).call(_context(), a)
    else:
        cls = MemorySearchTool if route == "search" else AgenticMemorySearchTool
        call = _tool(cls, plugin).call(_context(), query="tea", include_source=True)

    original = getattr(target, method)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause(*args, **kwargs):
        result = await original(*args, **kwargs)
        entered.set()
        await resume.wait()
        return result

    monkeypatch.setattr(target, method, pause)
    task = asyncio.create_task(call)
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await api.publish(rev, "switch", [[None, [[a, 0], [b, 0]]]], **opts)
    finally:
        resume.set()
        response = await task
    if route == "plugin":
        assert response == []
    elif route == "read":
        assert json.loads(response)["status"] == "not_found"
    else:
        assert json.loads(response)["results"] == []


@pytest.mark.asyncio
async def test_forget_managed_event_does_not_promise_restore(session):
    plugin, api, _, _, opts = session
    _, _, request = await test_organize_replacement.pair(session)
    await api.publish(*request, **opts)
    hit = json.loads(await _tool(MemorySearchTool, plugin).call(_context(), "tea"))
    event = hit["results"][0]["id"]
    result = json.loads(await _tool(MemoryForgetTool, plugin).call(_context(), [event]))
    assert result["forgotten"] and result["archived_count"] == 1
    assert not result["reversible"] and "WebUI" not in result["note"]
    assert not await plugin.initializer.memory_engine.restore_memory(event)
