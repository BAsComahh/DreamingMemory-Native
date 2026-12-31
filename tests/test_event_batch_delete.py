"""Dashboard deletion reports from a real, isolated LM engine."""

from unittest.mock import AsyncMock

import pytest

from astrbot_plugin_livingmemory.core.memory_scope import adapter_access
from tests import test_native_events as native
from tests import test_organize_atoms as lab
from tests.test_page_api import _qp

graph_enabled = lab.graph_enabled
service = lab.service
session = lab.session
local_manager = native.local_manager
case = native.case
pytestmark = pytest.mark.asyncio


async def remove(plugin, ids, adapter="host"):
    with adapter_access({}, adapter, write=True), _qp(get_json={"memory_ids": ids}):
        return await plugin.page_api.batch_delete_memories()


async def test_uncommitted_stage_reports_cleanup_before_first_receipt(
    case, monkeypatch
):
    import asyncio

    plugin, engine, events, args = case
    insert = engine.add_memory
    keys = []

    async def lost(*a, **kw):
        keys.append(await insert(*a, **kw))
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(engine, "add_memory", lost)
        with pytest.raises(asyncio.CancelledError):
            await events.merge(*args)
    data = (await remove(plugin, keys))["data"]
    assert data["cleanup_pending_ids"] == keys and data["deleted_count"] == 0
    assert await remove(plugin, keys, adapter="different") == await remove(
        plugin, [999999], adapter="different"
    )
    assert (await events.recover())["status"] == "recovered"


async def test_mixed_batch_reports_only_visible_blocks_and_no_replay(case, monkeypatch):
    plugin, engine, events, args = case
    result = await events.merge(*args)
    source, event = args[0][0], result["ids"][0]
    plain = await lab.insert(plugin, "Only this document may be deleted.")
    foreign = await lab.insert(
        plugin, "Unrelated private scope.", origin="other:FriendMessage:bob"
    )
    delete = AsyncMock(wraps=engine.vector_retriever.delete_documents)
    monkeypatch.setattr(engine.vector_retriever, "delete_documents", delete)
    reply = await remove(plugin, [source, event, plain, str(plain), foreign, 99999])
    assert reply["status"] == "ok"
    data = reply["data"]
    assert data["deleted_ids"] == [plain] and data["deleted_count"] == 1
    assert data["total"] == 5 and data["failed_count"] == 4
    assert set(data["active_event_ids"]) == set(data["failed_ids"]) == {source, event}
    assert data["unavailable_count"] == 2 and data["cleanup_pending_ids"] == []
    assert await engine.get_memory(plain) is None
    assert await engine.get_memory(foreign)
    assert lab.FIRST in await lab.injected(plugin)
    hidden = await remove(plugin, [event], "other")
    assert hidden == await remove(plugin, [99999], "other")
    delete.assert_awaited_once_with([plain])
    assert (await events.undo(result["batch"]))["undone"]


async def test_undo_cleanup_pending_has_a_distinct_reason(case, monkeypatch):
    plugin, engine, events, args = case
    result = await events.merge(*args)
    event = result["ids"][0]
    with monkeypatch.context() as patch:
        patch.setattr(
            engine.graph_memory_manager,
            "batch_delete_memories",
            AsyncMock(side_effect=OSError("synthetic cleanup interruption")),
        )
        assert (await events.undo(result["batch"]))["cleanup_pending"]
    reply = await remove(plugin, [event])
    data = reply["data"]
    assert data["failed_count"] == 1 and data["deleted_count"] == 0
    assert data["failed_ids"] == data["cleanup_pending_ids"] == [event]
    assert data["active_event_ids"] == [] and not data["unavailable_count"]
    hidden = await remove(plugin, [event], "other")
    assert hidden == await remove(plugin, [99999], "other")
    done = await events.undo(result["batch"])
    assert done["undone"] and not done.get("cleanup_pending")
    assert lab.FIRST in await lab.injected(plugin)


async def test_no_lossy_id_conversion_or_replay_after_failure(case, monkeypatch):
    plugin, engine, _, args = case
    key = args[0][0]
    invalid = await remove(plugin, [True, key + 0.25, 2**70, f"0_{key}", f"+{key}"])
    assert invalid["data"]["deleted_count"] == 0
    assert invalid["data"]["failed_count"] == 5
    assert await engine.get_memory(key)
    fail = AsyncMock(side_effect=RuntimeError("internal document 99999"))
    monkeypatch.setattr(engine.vector_retriever, "delete_documents", fail)
    reply = await remove(plugin, [key])
    assert reply["status"] == "error" and "99999" not in str(reply)
    fail.assert_awaited_once_with([key])


async def test_registered_dashboard_route_respects_the_configured_adapter_range(case):
    plugin, engine, api, args = case
    managed = (await api.merge(*args))["ids"][0]
    external = await lab.insert(
        plugin, "Visible only to outside.", origin="outside:FriendMessage:bob"
    )
    plugin.config_manager.filtering_settings["shared_adapter_ids"] = ["host", "shared"]
    route, _ = plugin.context.web_apis[
        "/astrbot_plugin_livingmemory/page/memories/batch-delete"
    ]

    async def request(adapter, ids):
        with _qp(
            args={"adapter_id": adapter}, get_json={"memory_ids": ids}, method="POST"
        ):
            return (await route())["data"]

    assert await request("outside", [managed]) == await request("outside", [999999])
    data = await request("shared", [external, managed])
    assert data["active_event_ids"] == [managed] and data["unavailable_count"] == 1
    assert data["deleted_count"] == 0 and await engine.get_memory(external)
    assert (await request("outside", [external]))["deleted_ids"] == [external]


async def test_dashboard_explains_edit_protection_before_and_after_undo(case):
    plugin, engine, events, args = case
    result = await events.merge(*args)
    source = args[0][0]
    event = result["ids"][0]
    other = await lab.insert(plugin, "Unmanaged source.")
    plugin.config_manager.filtering_settings["shared_adapter_ids"] = ["host", "shared"]

    async def post(path, **payload):
        route, _ = plugin.context.web_apis[
            "/astrbot_plugin_livingmemory/page/memories/" + path
        ]
        with _qp(
            args={"adapter_id": "host"},
            get_json={"field": "type", "value": "EVENT", **payload},
            method="POST",
        ):
            return await route()

    foreign = await lab.insert(plugin, "Hidden.", origin="outside:FriendMessage:bob")
    assert await post("update", memory_id=foreign) == await post(
        "update", memory_id=99999
    )
    active = await post("update", memory_id=event)
    assert active["status"] == "error" and "受管" in active["message"]
    response = await post("batch-update", memory_ids=[source, event, other, foreign])
    assert response["data"]["updated_count"] == 1
    assert response["data"]["managed_ids"] == [source, event]
    assert (await events.undo(result["batch"]))["undone"]
    restored = await post(
        "update", memory_id=source, field="content", value="Replacement"
    )
    assert restored["status"] == "error" and "撤销后" in restored["message"]
    assert (await post("batch-update", memory_ids=[source]))["data"]["managed_ids"] == [
        source
    ]
    await remove(plugin, [source])
    assert await engine.get_memory(source) is None
    assert lab.FIRST not in await lab.injected(plugin)
