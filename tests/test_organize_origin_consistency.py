"""Skip conflicting provenance without changing old rows lacking a source window."""

import pytest
from astrbot_plugin_livingmemory.core.memory_scope import GLOBAL_MEMORY_SCOPE

from tests import test_plugin_recall
from tests.test_plugin_recall import ORIGIN, OTHER, create_grant

service = test_plugin_recall.service


@pytest.mark.asyncio
async def test_conflicting_source_window_is_not_a_visible_document(service):
    plugin, reader = service
    client = await plugin.context.service.require(
        "lxfight/astrbot_plugin_livingmemory", "memory-organize", timeout=0
    )
    ids = []
    for label, window in (("conflict", OTHER), ("match", ORIGIN), ("absent", None)):
        meta = {"source_session_id": ORIGIN}
        if window:
            meta["source_window"] = {"session_id": window}
        ids.append(
            await plugin.initializer.memory_engine.add_memory(
                "tea " + label, GLOBAL_MEMORY_SCOPE, persona_id="tea", metadata=meta
            )
        )
    options = {"allowed_scopes": [ORIGIN], "allowed_personas": ["tea"]}
    read = await create_grant(plugin, name="read", mode="background", **options)
    organizer = await create_grant(plugin, name="organize", mode="organize", **options)
    rows = await reader.resolve(ids, grant=read["token"], origin=ORIGIN)
    assert [r["id"] for r in rows] == ids[1:]
    page = await client.pending(grant=organizer["token"], origin=ORIGIN)
    assert {r["id"] for r in page["items"]} == set(ids[1:])
