"""Session-only replacement through LM's registry and native injection path."""

import asyncio
import sqlite3

import pytest
import pytest_asyncio

from astrbot_plugin_livingmemory.storage import organize_replacement
from tests import test_plugin_recall
from tests.test_plugin_blackbox import CONFIG
from tests.test_plugin_organize import injected
from tests.test_plugin_recall import ORIGIN, OTHER, create_grant

service = test_plugin_recall.service


@pytest.fixture(autouse=True)
def graph_enabled(monkeypatch):
    # Graph-only hits use AstrBot's document batch loader (serialized metadata).
    monkeypatch.setitem(CONFIG, "graph_memory", {"enabled": True})


async def grant(plugin, name, mode="replace", persona="tea"):
    return await create_grant(
        plugin,
        name=name,
        mode=mode,
        allowed_scopes=[ORIGIN],
        allowed_personas=[persona],
    )


@pytest_asyncio.fixture
async def session(service):
    plugin, _ = service
    plugin.config_manager.filtering_settings["memory_scope_mode"] = "session"
    api = await plugin.context.service.require(
        "lxfight/astrbot_plugin_livingmemory", "memory-organize", timeout=0
    )

    async def add(text, origin=ORIGIN, **meta):
        return await plugin.initializer.memory_engine.add_memory(
            text,
            origin,
            persona_id="tea",
            atoms=[],
            metadata={"source_session_id": origin, **meta},
        )

    key = await grant(plugin, "tea-replacement")
    opts = dict(origin=ORIGIN, grant=key["token"], replace=True)
    return plugin, api, add, key, opts


@pytest.mark.asyncio
async def test_one_native_hit_survives_revoke_and_rebuild_until_explicit_undo(session):
    plugin, api, add, key, opts = session
    engine = plugin.initializer.memory_engine
    first, second = "tea jasmine。", "tea oolong。"
    a, b = await add(first), await add(second)
    recall = plugin.config_manager.recall_engine
    recall["top_k"] = 1
    before = await injected(plugin)
    assert before.count("记忆 #") == 1 and (first in before) != (second in before)

    rev = (await api.pending(**opts))["revision"]
    groups = [[None, [[a, 0], [b, 0]]]]
    batch = await api.publish(rev, "r1", groups, **opts)
    assert type(batch) is int
    assert await api.publish(rev, "r1", groups, **opts) == batch
    # No post-recall projection may supply the second fact.
    plugin.event_handler._memory_recall.organizer = None
    merged = await injected(plugin)
    assert merged.count("记忆 #") == 1 and first + second in merged

    await plugin.page_api.external_handler.get_service().revoke_key(key["key"]["id"])
    with pytest.raises(PermissionError):
        await api.pending(**opts)
    assert (await engine.get_memory_record(a))["text"] == first
    assert (await engine.get_memory_record(b))["text"] == second
    assert await engine.restore_memory(a) is False
    recall["top_k"] = 5
    assert await injected(plugin) == merged
    rebuilt = await plugin.initializer.index_validator.rebuild_indexes(
        engine, force_full_vector=True
    )
    assert rebuilt["success"] and rebuilt["switched"] and not rebuilt["errors"]
    assert await injected(plugin) == merged

    opts["grant"] = (await grant(plugin, "tea-recovery"))["token"]
    current = await api.pending(**opts)
    assert current["batch"] == batch
    await api.undo(current["revision"], batch, **opts)
    restored = await injected(plugin)
    assert restored.count("记忆 #") == 2 and first + second not in restored
    assert restored.count(first) == restored.count(second) == 1
    recall["top_k"] = 1
    assert await injected(plugin) == before


@pytest.mark.asyncio
async def test_replacement_preserves_remainder_and_unselected_document(session):
    plugin, api, add, _, opts = session
    a = await add("tea jasmine。tea spare mug。")
    b = await add("tea oolong。")
    await add("tea untouched。")
    rev = (await api.pending(**opts))["revision"]
    groups = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    with pytest.raises(ValueError):
        await api.publish(rev, "incomplete", groups[:1], **opts)
    await api.publish(rev, "whole", groups, **opts)
    after = await injected(plugin)
    assert after.count("记忆 #") == 3
    assert after.count("tea jasmine。tea oolong。") == 1
    assert after.count("tea spare mug。") == after.count("tea untouched。") == 1


@pytest.mark.asyncio
async def test_replacement_rejects_wrong_authority_and_unsafe_sources(session):
    plugin, api, add, _, opts = session
    a = await add("tea jasmine。")
    b = await add("tea oolong。")
    other = await add("tea other。", OTHER)
    private = await add("tea private。", visibility="private")
    context = await add("tea meeting。", key_facts=["Room 502"])
    long = await add("tea " + "x" * 390 + "。")
    before = await injected(plugin)
    rev = (await api.pending(**opts))["revision"]
    with pytest.raises(PermissionError):
        await api.pending(origin=ORIGIN, grant=opts["grant"])
    old = (await grant(plugin, "tea-projection", mode="organize"))["token"]
    wrong = (await grant(plugin, "coffee-replacement", persona="coffee"))["token"]
    for change in (dict(grant=old), dict(grant=wrong), dict(origin=OTHER)):
        with pytest.raises(PermissionError):
            await api.pending(**(opts | change))

    for doc in (other, private, context, long):
        refs = [[a, 0], [doc, 0]]
        with pytest.raises(ValueError):
            await api.publish(rev, f"bad-{doc}", [[None, refs]], **opts)
    duplicate = [[None, [[a, 0], [b, 0], [a, 0]]]]
    with pytest.raises(ValueError):
        await api.publish(rev, "duplicate", duplicate, **opts)
    with pytest.raises(ValueError):
        await api.publish(rev, "no-event", [["standalone", [[a, 0]]]], **opts)
    assert await injected(plugin) == before
    plugin.config_manager.filtering_settings["memory_scope_mode"] = "global"
    with pytest.raises(PermissionError):
        await api.pending(**opts)


async def pair(session):
    _, api, add, _, opts = session
    a = await add("tea north。", time_tags=["Monday"])
    b = await add("tea south。", time_tags=["Friday"])
    page = await api.pending(**opts)
    return a, b, (page["revision"], "pair", [[None, [[a, 0], [b, 0]]]])


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", ["archive", "delete"])
async def test_source_removal_cannot_resurrect_either_side(session, remove):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    a, b, request = await pair(session)
    batch = await api.publish(*request, **opts)
    text = await injected(plugin)
    assert "tea north。tea south。" in text and "Monday - Friday" in text
    assert not await engine.update_memory(b, {"metadata": {"status": "active"}})
    if remove == "archive":
        assert await engine.archive_memories([a]) == 1
        assert not await engine.restore_memory(a)
    else:
        assert await engine.delete_memory(a)
    assert "tea " not in await injected(plugin)
    page = await api.pending(**opts)
    with pytest.raises(ValueError, match="changed"):
        await api.undo(page["revision"], batch, **opts)
    assert "tea " not in await injected(plugin)


@pytest.mark.asyncio
async def test_read_mid_batch_delete_cannot_cache_a_retired_event(session, monkeypatch):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    a, _, request = await pair(session)
    await api.publish(*request, **opts)
    assert engine.recall_cache.active
    delete = engine.vector_retriever.delete_documents
    observed = []

    async def interleave(ids):
        observed.append(await injected(plugin))
        return await delete(ids)

    monkeypatch.setattr(engine.vector_retriever, "delete_documents", interleave)
    assert await engine.batch_delete_memories([a]) == 1
    assert "tea north。tea south。" in observed[0]
    assert "tea " not in await injected(plugin)


@pytest.mark.asyncio
async def test_rollback_after_switch_and_simultaneous_delivery(session, monkeypatch):
    plugin, api, _, _, opts = session
    a, b, request = await pair(session)
    before = await injected(plugin)
    original = organize_replacement.activate

    def fail_after_writes(*args):
        original(*args)
        raise sqlite3.IntegrityError("injected failure before receipt")

    with monkeypatch.context() as patch:
        patch.setattr(organize_replacement, "activate", fail_after_writes)
        with pytest.raises(sqlite3.IntegrityError):
            await api.publish(*request, **opts)
    assert await injected(plugin) == before
    assert (await api.pending(**opts))["batch"] == 0
    assert plugin.initializer.index_validator._get_vector_ids() == {a, b}
    assert await asyncio.gather(*(api.publish(*request, **opts) for _ in range(2))) == [
        1,
        1,
    ]
    assert (await injected(plugin)).count("记忆 #") == 1
    with pytest.raises(ValueError, match="fingerprint"):
        await api.publish(*request[:2], [[None, [[b, 0], [a, 0]]]], **opts)


@pytest.mark.asyncio
async def test_in_flight_injection_cannot_escape_switch(session, monkeypatch):
    plugin, api, _, _, opts = session
    _, _, request = await pair(session)
    assert (await injected(plugin)).count("记忆 #") == 2
    started, resume = asyncio.Event(), asyncio.Event()

    async def paused_profile(*args):
        started.set()
        await resume.wait()
        return ""

    monkeypatch.setattr(
        plugin.event_handler._memory_recall,
        "_load_profile_injection_text",
        paused_profile,
    )
    old = asyncio.create_task(injected(plugin))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await api.publish(*request, **opts)
    finally:
        resume.set()
    assert "tea " not in await old
    assert "tea north。tea south。" in await injected(plugin)


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_key", [True, False])
async def test_revocation_during_staging_stops_the_next_write(
    session, monkeypatch, revoke_key
):
    plugin, api, add, key, opts = session
    engine = plugin.initializer.memory_engine
    a = await add("tea sugar。tea spare。")
    b = await add("tea milk。")
    before = await injected(plugin)
    rev = (await api.pending(**opts))["revision"]
    groups = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    actual = engine.add_memory
    written = []

    async def revoke(*args, **kwargs):
        written.append(await actual(*args, **kwargs))
        assert await injected(plugin) == before
        if revoke_key:
            await plugin.page_api.external_handler.get_service().revoke_key(
                key["key"]["id"]
            )
        else:
            plugin.config_manager.filtering_settings["use_persona_filtering"] = False
        return written[-1]

    monkeypatch.setattr(engine, "add_memory", revoke)
    with pytest.raises(PermissionError):
        await api.publish(rev, "revoke", groups, **opts)
    assert len(written) == 1
    assert await engine.get_memory_record(written[0]) is None
    plugin.config_manager.filtering_settings["use_persona_filtering"] = True
    assert await injected(plugin) == before


@pytest.mark.asyncio
async def test_undo_rechecks_source_indexes_and_blocks_stale_update(
    session, monkeypatch
):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    a, _, request = await pair(session)
    old = await engine.get_memory_record(a)
    batch = await api.publish(*request, **opts)
    # Replay a whole-column write prepared before the switch.
    with sqlite3.connect(engine.db_path) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE documents SET metadata=? WHERE id=?", (old["metadata"], a))
    current = await api.pending(**opts)
    monkeypatch.setattr(plugin.initializer.index_validator, "_get_vector_ids", set)
    with pytest.raises(ValueError, match="vector"):
        await api.undo(current["revision"], batch, **opts)
    assert "tea north。tea south。" in await injected(plugin)
