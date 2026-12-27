"""Context must not disappear when an unrelated component can still be grouped."""

import pytest
from astrbot_plugin_livingmemory.core.memory_scope import GLOBAL_MEMORY_SCOPE

from tests import test_plugin_recall
from tests.test_plugin_organize import injected
from tests.test_plugin_recall import ORIGIN, create_grant

service = test_plugin_recall.service


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [True, False])
async def test_projection_retains_metadata_and_groups_independent_hits(
    service, standalone
):
    plugin, _ = service
    api = await plugin.context.service.require(
        "lxfight/astrbot_plugin_livingmemory", "memory-organize", timeout=0
    )
    key = await create_grant(
        plugin, mode="organize", allowed_scopes=[ORIGIN], allowed_personas=["tea"]
    )
    opts = {"grant": key["token"], "origin": ORIGIN}

    async def add(text, **extra):
        return await plugin.initializer.memory_engine.add_memory(
            text,
            GLOBAL_MEMORY_SCOPE,
            persona_id="tea",
            atoms=[],
            metadata={"source_session_id": ORIGIN, **extra},
        )

    a = await add(
        "tea Jasmine | Room 502",
        persona_summary="tea Jasmine",
        summary_schema_version="v2",
        key_facts=["Room 502"],
        participant_identities=[{"display_name": "Bee", "sender_id": "12345678"}],
        time_tags=["last Sunday"],
    )
    b = await add("tea extra。")
    c = await add("tea mint。")
    d = await add("tea green。")
    before = await injected(plugin)
    fields = ("Room 502", "Bee#5678", "last Sunday")
    assert all(x in before for x in fields)
    component = ["standalone", [[a, 0]]] if standalone else [None, [[a, 0], [b, 0]]]
    groups = [component, [None, [[c, 0], [d, 0]]]]
    batch = await api.publish(
        (await api.pending(**opts))["revision"], "context", groups, **opts
    )
    after = await injected(plugin)
    assert all(x in after for x in fields)
    assert "tea mint。tea green。" in after
    assert "tea Jasmine" in after.splitlines()
    assert "tea extra。" in after.splitlines()
    await api.undo((await api.pending(**opts))["revision"], batch, **opts)
    assert await injected(plugin) == before
