"""Real private registry, atom lifecycle, storage and automatic injection."""

import asyncio
import json
import sqlite3
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio

from astrbot_plugin_livingmemory.core import atom_event_recall, organize_atoms
from astrbot_plugin_livingmemory.storage import organize_store

from astrbot_plugin_livingmemory.core.processors.memory_processor_parse import (
    build_storage_format,
)
from astrbot_plugin_livingmemory.core.utils.formatting import (
    format_memories_for_injection,
)
from tests import test_plugin_recall
from tests.test_plugin_blackbox import CONFIG, _Event
from tests.test_plugin_recall import ORIGIN, OTHER, create_grant

service = test_plugin_recall.service


FIRST = "tea rehearsal starts at nine。"
SECOND = "tea rehearsal moved to portico seven。"
SPARE = "the rusty bicycle is with the mechanic。"


@pytest.fixture(autouse=True)
def graph_enabled(monkeypatch, request):
    # Graph-only hits use AstrBot's document batch loader (serialized metadata).
    monkeypatch.setitem(
        CONFIG, "graph_memory", {"enabled": getattr(request, "param", True)}
    )


async def grant(plugin, name, mode="atom_events", persona="tea"):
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

    key = await grant(plugin, "tea-events")
    opts = dict(origin=ORIGIN, grant=key["token"])
    return plugin, api, add, key, opts


async def injected(plugin):
    event = _Event(ORIGIN)
    event.sender_id = "alice"
    req = SimpleNamespace(prompt="what tea do I like", extra_user_content_parts=[])
    await plugin.handle_memory_recall(event, req)
    return "".join(part.text for part in req.extra_user_content_parts)


async def insert(plugin, *facts, origin=ORIGIN, persona="tea", **extra):
    text, meta = build_storage_format(
        "", dict(summary="stale parent", key_facts=list(facts)), False
    )
    meta.update(
        source_session_id=origin,
        participant_identities=[
            dict(sender_id=origin.split(":", 2)[-1], display_name="Lee")
        ],
    )
    meta.update(extra)
    return await plugin.initializer.memory_engine.add_memory(
        text, origin, persona_id=persona, metadata=meta
    )


async def pair(session):
    plugin, api, _, _, opts = session
    a = await insert(plugin, FIRST, SPARE, time_tags=["Monday"])
    b = await insert(plugin, SECOND, time_tags=["Friday"])
    page = await api.pending(**opts)
    plan = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    return a, b, opts, (page["revision"], "first-plan", plan)


async def ownership(plugin):
    db = plugin.initializer.memory_engine.db_connection
    sql = (
        "SELECT d.doc_id,d.text,d.metadata,a.id,a.parent_memory_id,a.status,"
        "a.content,a.expires_at FROM documents d INNER JOIN memory_atoms a "
        "ON a.parent_memory_id=d.id ORDER BY d.id, a.id"
    )
    return [tuple(row) for row in await db.execute_fetchall(sql)]


@pytest.mark.asyncio
async def test_real_atom_event_in_one_slot_and_scoped_undo(session):
    plugin, api, _, _, opts = session
    a = await insert(plugin, FIRST, SPARE, time_tags=["Monday"])
    b = await insert(plugin, SECOND, time_tags=["Friday"])
    await insert(plugin, "tea rehearsal stranger", origin=OTHER)
    await insert(plugin, "tea rehearsal another persona", persona="coffee")
    plugin.config_manager.recall_engine["top_k"] = 1
    before = await injected(plugin)
    assert before.count("记忆 #") == 1 and (FIRST in before) != (SECOND in before)
    pending = await api.pending(**opts)
    assert [(r["id"], r["parts"]) for r in pending["items"]] == [
        (a, [FIRST, SPARE]),
        (b, [SECOND]),
    ]
    owners = await ownership(plugin)
    plan = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    request = pending["revision"], "tea-native", plan
    batch = await api.publish(*request, **opts)
    assert await api.publish(*request, **opts) == batch
    assert await ownership(plugin) == owners
    seen = await injected(plugin)
    assert seen.count("记忆 #") == 1 and FIRST in seen and SECOND in seen
    assert "Monday" in seen and "Friday" in seen and "Lee#lice" in seen
    assert not any(
        x in seen for x in (SPARE, "stale parent", "stranger", "another persona")
    )
    plugin.config_manager.recall_engine["top_k"] = 5
    all_hits = await injected(plugin)
    assert all_hits.count("记忆 #") == 2
    assert all(all_hits.count(s) == 1 for s in (FIRST, SECOND, SPARE))
    assert "stale parent" not in all_hits
    plugin.config_manager.recall_engine["top_k"] = 1
    current = await api.pending(**opts)
    assert current["batch"] == batch and not current["items"]
    await api.undo(current["revision"], batch, **opts)
    assert await injected(plugin) == before
    assert await ownership(plugin) == owners


@pytest.mark.asyncio
async def test_reference_lifecycle_and_cache_never_read_the_parent_summary(session):
    plugin, api, _, _, _ = session
    a, b, opts, request = await pair(session)
    engine = plugin.initializer.memory_engine
    batch = await api.publish(*request, **opts)
    assert FIRST in await injected(plugin)
    assert FIRST in await injected(plugin)
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=1 WHERE parent_memory_id=? AND content=?",
            (a, FIRST),
        )
    text = await injected(plugin)
    assert FIRST not in text and "stale parent" not in text
    assert SECOND in text and SPARE in text
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET status='forgotten' WHERE parent_memory_id=?", (b,)
        )
    text = await injected(plugin)
    assert SPARE in text and FIRST not in text and SECOND not in text
    engine.atom_enabled = False
    current = await api.pending(**opts)
    assert not current["items"]
    for stage in ("published", "undone"):
        if stage == "undone":
            await api.undo(current["revision"], batch, **opts)
        text = await injected(plugin)
        assert not any(s in text for s in (FIRST, SECOND, "stale parent"))
    engine.atom_enabled = True
    restored = await injected(plugin)
    assert SPARE in restored and FIRST not in restored and SECOND not in restored


@pytest.mark.asyncio
async def test_grant_revocation_does_not_resume_events_under_a_different_grant(session):
    plugin, api, _, key, _ = session
    _, _, opts, request = await pair(session)
    batch = await api.publish(*request, **opts)
    assert SECOND in await injected(plugin)
    await plugin.page_api.external_handler.get_service().revoke_key(key["key"]["id"])
    with pytest.raises(PermissionError):
        await api.pending(**opts)
    opts["grant"] = (await grant(plugin, "another-grant"))["token"]
    current = await api.pending(**opts)
    assert current["batch"] == batch and not current["items"]
    seen = await injected(plugin)
    assert not any(x in seen for x in (FIRST, SECOND, SPARE, "stale parent"))
    await api.undo(current["revision"], batch, **opts)
    assert SECOND in await injected(plugin)


@pytest.mark.asyncio
async def test_reader_and_changed_atom_cannot_write_an_event(session):
    plugin, api, _, _, _ = session
    a, _, opts, request = await pair(session)
    preview = await grant(plugin, "reader", mode="background")
    with pytest.raises(PermissionError):
        await api.publish(*request, **(opts | {"grant": preview["token"]}))
    with pytest.raises(ValueError, match="incomplete"):
        await api.publish(request[0], "partial", request[2][:1], **opts)
    engine = plugin.initializer.memory_engine
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET content='a new atom' WHERE parent_memory_id=? AND content=?",
            (a, FIRST),
        )
    with pytest.raises(ValueError, match="stale"):
        await api.publish(*request, **opts)
    assert (await api.pending(**opts))["batch"] == 0


async def ask(plugin, query):
    event = _Event(ORIGIN)
    event.sender_id, event.message_str = "alice", query
    req = SimpleNamespace(prompt=query, extra_user_content_parts=[])
    await plugin.handle_memory_recall(event, req)
    return "".join(p.text for p in req.extra_user_content_parts)


@pytest.mark.asyncio
async def test_standalone_can_win_and_partial_hit_never_fetches_its_sibling(
    session, monkeypatch
):
    plugin, api, _, _, _ = session
    a, b, opts, request = await pair(session)
    await api.publish(*request, **opts)
    plugin.config_manager.recall_engine["top_k"] = 1
    solo = await ask(plugin, "rusty bicycle mechanic")
    assert SPARE in solo and FIRST not in solo and SECOND not in solo
    engine = plugin.initializer.memory_engine
    original = engine.search_memories

    async def only_b(**args):
        candidates = await original(**args)
        assert {r.doc_id for r in candidates} == {a, b}
        return [r for r in candidates if r.doc_id == b]

    monkeypatch.setattr(engine, "search_memories", only_b)
    seen = await injected(plugin)
    assert SECOND in seen and FIRST not in seen and SPARE not in seen
    assert "Friday" in seen and "Monday" not in seen


@pytest.mark.asyncio
async def test_second_batch_keeps_the_first_and_cannot_bind_its_sources(session):
    plugin, api, _, key, _ = session
    a, b, opts, request = await pair(session)
    assert await asyncio.gather(*(api.publish(*request, **opts) for _ in range(2))) == [
        1,
        1,
    ]
    c = await insert(plugin, "tea canopy in the garden。")
    d = await insert(plugin, "tea canopy has green ribbon。")
    page = await api.pending(**opts)
    assert [r["id"] for r in page["items"]] == [c, d]
    with pytest.raises(ValueError):
        await api.publish(
            page["revision"], "rebind", [[None, [[a, 0], [b, 0]]]], **opts
        )
    batch = await api.publish(
        page["revision"], "canopy", [[None, [[c, 0], [d, 0]]]], **opts
    )
    assert batch == 2
    plugin.config_manager.recall_engine["top_k"] = 8
    text = await injected(plugin)
    assert text.count("记忆 #") == 3 and all(
        s in text for s in (FIRST, SECOND, SPARE, "garden", "ribbon")
    )
    current = await api.pending(**opts)
    assert not current["items"]
    with pytest.raises(ValueError):
        await api.undo(current["revision"], 1, **opts)
    assert await api.undo(current["revision"], batch, **opts) == 3
    assert (await injected(plugin)).count("记忆 #") == 4
    assert {r["id"] for r in (await api.pending(**opts))["items"]} == {c, d}
    assert await api.publish(*request, **opts) == 1
    rows = await plugin.initializer.memory_engine.db_connection.execute_fetchall(
        "SELECT revision, count(*) FROM organize_atom_refs JOIN organize_atom_parents USING(parent_uid) GROUP BY revision"
    )
    assert [tuple(r) for r in rows] == [(1, 3)]
    await plugin.page_api.external_handler.get_service().revoke_key(key["key"]["id"])
    opts["grant"] = (await grant(plugin, "recovery"))["token"]
    previous = await api.pending(**opts)
    assert previous["batch"] == 1 and FIRST not in await injected(plugin)
    with pytest.raises(ValueError, match="stale"):
        await api.undo(page["revision"], 1, **opts)
    assert await api.undo(previous["revision"], 1, **opts) == 4
    assert await api.publish(*request, **opts) == 1
    empty = await api.pending(**opts)
    assert empty["batch"] == 0 and {r["id"] for r in empty["items"]} == {a, b, c, d}
    assert FIRST in await injected(plugin)
    assert await api.publish(empty["revision"], "fresh", request[2], **opts) == 5


@pytest.mark.asyncio
async def test_rollback_after_inserting_links_has_no_mixed_state(session, monkeypatch):
    plugin, api, _, _, _ = session
    _, _, opts, request = await pair(session)
    original = organize_store.publish
    before = await injected(plugin)

    def fail(*args):
        original(*args)
        raise sqlite3.IntegrityError("transaction fault")

    with monkeypatch.context() as patch:
        patch.setattr(organize_store, "publish", fail)
        with pytest.raises(sqlite3.IntegrityError, match="transaction fault"):
            await api.publish(*request, **opts)
    assert (await api.pending(**opts))["batch"] == 0
    assert await injected(plugin) == before
    assert await api.publish(*request, **opts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["expire", "remove", "visibility", "grant", "persona", "undo"]
)
async def test_last_await_cannot_revive_cached_or_unauthorized_facts(
    session, monkeypatch, change
):
    plugin, api, _, key, _ = session
    a, _, opts, request = await pair(session)
    engine = plugin.initializer.memory_engine
    batch = await api.publish(*request, **opts)
    current = await api.pending(**opts)
    assert FIRST in await injected(plugin)
    assert engine.recall_cache.active
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(*_):
        entered.set()
        await release.wait()
        return ""

    monkeypatch.setattr(
        plugin.event_handler._memory_recall, "_load_profile_injection_text", pause
    )
    inflight = asyncio.create_task(injected(plugin))
    try:
        await asyncio.wait_for(entered.wait(), timeout=6)
        if change == "expire":
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE memory_atoms SET expires_at=1 WHERE content=?", (FIRST,)
                )
        elif change == "remove":
            assert await engine.delete_memory(a)
        elif change == "visibility":
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE documents SET metadata=json_set(metadata,'$.disclosed',0) WHERE id=?",
                    (a,),
                )
        elif change == "grant":
            await plugin.page_api.external_handler.get_service().revoke_key(
                key["key"]["id"]
            )
        elif change == "persona":
            plugin.config_manager.filtering_settings["use_persona_filtering"] = False
        else:
            await api.undo(current["revision"], batch, **opts)
    finally:
        release.set()
    partial = await inflight
    assert FIRST not in partial and "stale parent" not in partial
    if change == "expire":
        assert SPARE in partial and SECOND in partial
    elif change in ("grant", "persona", "undo"):
        assert SECOND not in partial and SPARE not in partial


@pytest.mark.asyncio
async def test_expiry_does_not_shift_ordinals_or_match_equal_text_elsewhere(session):
    plugin, api, _, _, _ = session
    a, b, opts, request = await pair(session)
    await api.publish(*request, **opts)
    engine = plugin.initializer.memory_engine
    other = await insert(plugin, FIRST)
    async with engine._write_transaction() as db:
        await db.execute(
            "DELETE FROM memory_atoms WHERE parent_memory_id=? AND content=?",
            (a, FIRST),
        )
    text = await injected(plugin)
    assert text.count(FIRST) == 1
    blocks = text.split("\n\n")
    assert not any(
        SECOND in block and (SPARE in block or FIRST in block) for block in blocks
    )
    assert SPARE in text and SECOND in text
    pending = await api.pending(**opts)
    assert [row["id"] for row in pending["items"]] == [other]
    assert await engine.archive_memories([b]) == 1
    assert SECOND not in await injected(plugin)


@pytest.mark.asyncio
async def test_parent_and_atom_owner_constraints_are_independent(session):
    plugin, api, _, _, opts = session
    valid = await insert(plugin, FIRST)
    await insert(
        plugin,
        SECOND,
        participant_identities=[dict(sender_id="bob", display_name="Lee")],
    )
    await insert(plugin, SECOND, source_session_id=OTHER)
    await insert(plugin, SECOND, source_window={"session_id": OTHER})
    await insert(plugin, SECOND, visibility="private", disclosed=False)
    bad = await insert(plugin, "tea wrong atom owner。")
    engine = plugin.initializer.memory_engine
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET session_id=? WHERE parent_memory_id=?",
            (OTHER, bad),
        )
    assert [r["id"] for r in (await api.pending(**opts))["items"]] == [valid]


@pytest.mark.asyncio
async def test_atom_metadata_cannot_contradict_the_private_scope(session):
    plugin, api, _, _, opts = session
    valid = await insert(plugin, FIRST)
    await insert(plugin, SECOND, sender_id="bob")
    await insert(plugin, SECOND, source_window={"persona_id": "coffee"})
    conflicts = [
        {"session_id": OTHER},
        {"persona_id": "coffee"},
        {"source_session_id": OTHER},
        {"source_window": {"session_id": OTHER}},
        {"source_windows": [{"session_id": OTHER}]},
        {"sender_id": "bob"},
        {"visibility": "private"},
        {"disclosed": False},
        {"status": "archived"},
        {"superseded_by": 1},
        {"participant_identities": [{"sender_id": "bob"}]},
    ]
    engine = plugin.initializer.memory_engine
    for fields in conflicts:
        key = await insert(plugin, SECOND)
        async with engine._write_transaction() as db:
            await db.execute(
                "UPDATE memory_atoms SET metadata=json_patch(metadata, ?) "
                "WHERE parent_memory_id=?",
                (json.dumps(fields), key),
            )
    page = await api.pending(**opts)
    assert [r["id"] for r in page["items"]] == [valid]


@pytest.mark.asyncio
async def test_two_slots_keep_an_independent_hit_and_discrete_source_dates(
    session, monkeypatch
):
    plugin, api, _, key, opts = session
    a = await insert(plugin, FIRST, time_tags=["2026-12-02"])
    b = await insert(plugin, SECOND, time_tags=["2026-12-05"])
    third = "tea rehearsal lanterns need batteries。"
    c = await insert(plugin, third)
    page = await api.pending(**opts)
    assert [r.get("time_tags") for r in page["items"]] == [
        ["2026-12-02"],
        ["2026-12-05"],
        [],
    ]
    await api.publish(page["revision"], "two-slots", [[None, [[a, 0], [b, 0]]]], **opts)
    plugin.config_manager.recall_engine["top_k"] = 2
    engine = plugin.initializer.memory_engine
    search = engine.search_memories
    sizes = []
    filler = False

    async def ranked(**kwargs):
        sizes.append(kwargs["k"])
        rows = await search(**kwargs)
        rows.sort(key=lambda h: [a, b, c].index(h.doc_id))
        if filler:
            for row in rows:
                if row.doc_id == b:
                    row.score_breakdown["recent_memory"] = 1
        return rows

    monkeypatch.setattr(engine, "search_memories", ranked)
    text = await injected(plugin)
    assert text.count("记忆 #") == 2
    assert all(text.count(s) == 1 for s in (FIRST, SECOND, third))
    assert "2026-12-02、2026-12-05" in text
    filler = True
    text = await injected(plugin)
    assert SECOND not in text and FIRST in text and third in text
    assert "2026-12-05" not in text
    filler = False
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=1 WHERE parent_memory_id=?", (b,)
        )
    expired = await injected(plugin)
    assert SECOND not in expired and "2026-12-05" not in expired
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=created_at+86400 WHERE parent_memory_id=?",
            (b,),
        )
    await plugin.page_api.external_handler.get_service().revoke_key(key["key"]["id"])
    await injected(plugin)
    assert sizes == [10, 10, 2, 2]


def test_total_budget_does_not_cut_an_event_before_its_correction():
    prefix = [{"content": str(i) * 370} for i in range(7)]
    event = {"source_ids": [1, 2], "content": FIRST + "y" * 300 + SECOND}
    total = len(format_memories_for_injection([*prefix, event], max_chars=5000))
    prefix[-1]["content"] = "z" * (370 - (total - 3008))
    full = format_memories_for_injection([*prefix, event], max_chars=3008)
    assert len(full) == 3008 and FIRST in full and SECOND in full
    limited = format_memories_for_injection([*prefix, event])
    assert limited == format_memories_for_injection(prefix)
    assert format_memories_for_injection([event], max_chars=300) == ""
    assert FIRST in format_memories_for_injection(
        [{"content": event["content"]}], max_chars=300
    )


@pytest.mark.asyncio
async def test_one_filler_slot_keeps_both_parts_of_its_own_correction(
    session, monkeypatch
):
    plugin, api, _, _, opts = session
    first, correction = "tea delivery was Monday。", "now moved to Tuesday。"
    a = await insert(plugin, FIRST, first, correction)
    b = await insert(plugin, SECOND)
    plan = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1], [a, 2]]]]
    page = await api.pending(**opts)
    await api.publish(page["revision"], "filler", plan, **opts)
    plugin.config_manager.recall_engine["top_k"] = 2
    engine = plugin.initializer.memory_engine
    search = engine.search_memories

    async def with_filler(**kwargs):
        rows = await search(**kwargs)
        rows.sort(key=lambda h: h.doc_id != b)
        for row in rows:
            if row.doc_id == a:
                row.score_breakdown["recent_memory"] = 1.0
        return rows

    monkeypatch.setattr(engine, "search_memories", with_filler)
    text = await injected(plugin)
    assert text.count("记忆 #") == 2
    assert FIRST not in text and SECOND in text
    assert first + " " + correction in text


@pytest.mark.asyncio
async def test_limit_is_the_injected_line_including_word_boundaries(session):
    plugin, api, _, _, opts = session
    a = await insert(plugin, "A" * 200)
    b = await insert(plugin, "B" * 200)
    page = await api.pending(**opts)
    assert [r["id"] for r in page["items"]] == [a, b]
    with pytest.raises(ValueError, match="too long"):
        await api.publish(page["revision"], "space", [[None, [[a, 0], [b, 0]]]], **opts)
    assert not (await api.pending(**opts))["batch"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoke", "expire", "persona", "disable"])
async def test_stale_snapshot_cannot_cross_the_last_thread_handoff(
    session, monkeypatch, change
):
    plugin, api, _, key, _ = session
    _, _, opts, request = await pair(session)
    await api.publish(*request, **opts)
    engine = plugin.initializer.memory_engine
    start, release = threading.Event(), threading.Event()
    original = atom_event_recall._resolve

    def paused(*args):
        result = original(*args)
        start.set()
        assert release.wait(8)
        return result

    monkeypatch.setattr(atom_event_recall, "_resolve", paused)
    pending = asyncio.create_task(injected(plugin))
    try:
        assert await asyncio.to_thread(start.wait, 6)
        if change == "revoke":
            await plugin.page_api.external_handler.get_service().revoke_key(
                key["key"]["id"]
            )
        elif change == "expire":
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE memory_atoms SET expires_at=1 WHERE content=?", (FIRST,)
                )
        elif change == "persona":
            plugin.config_manager.filtering_settings["use_persona_filtering"] = False
        else:
            engine.atom_enabled = False
    finally:
        release.set()
    assert FIRST not in await pending


@pytest.mark.asyncio
async def test_only_ranked_hits_combine_and_no_remote_rerank_expansion(
    session, monkeypatch
):
    plugin, api, _, _, _ = session
    a, b, opts, request = await pair(session)
    await api.publish(*request, **opts)
    engine = plugin.initializer.memory_engine
    original = engine.search_memories
    plugin.config_manager.recall_engine["top_k"] = 1
    seen = []

    async def with_filler(**args):
        hits = await original(**args)
        seen.append(args["k"])
        hits.sort(key=lambda h: h.doc_id != a)
        for hit in hits:
            if hit.doc_id == b:
                hit.score_breakdown["recent_memory"] = 1.0
        return hits

    monkeypatch.setattr(engine, "search_memories", with_filler)
    first = await injected(plugin)
    assert FIRST in first and SECOND not in first and seen == [8]
    previous = engine.config.get("rerank_enabled")

    async def observe_ordinary(**args):
        seen.append(args["k"])
        return []

    monkeypatch.setattr(engine, "search_memories", observe_ordinary)
    try:
        engine.config["rerank_enabled"] = True
        await injected(plugin)
        assert seen == [8, 1]
    finally:
        engine.config["rerank_enabled"] = previous


@pytest.mark.asyncio
async def test_preview_window_moving_past_the_batch_does_not_erase_its_links(session):
    plugin, api, add, _, _ = session
    _, _, opts, request = await pair(session)
    batch = await api.publish(*request, **opts)
    for n in range(201):
        await add(f"Other record {n}")
    current = await api.pending(**opts)
    assert not current["items"]
    plugin.config_manager.recall_engine["top_k"] = 1
    seen = await ask(plugin, "tea rehearsal")
    assert FIRST in seen and SECOND in seen and SPARE not in seen
    await api.undo(current["revision"], batch, **opts)
    after = await ask(plugin, "tea rehearsal")
    assert (FIRST in after) != (SECOND in after)


@pytest.mark.asyncio
async def test_disappearing_only_hit_is_not_a_plain_document(session, monkeypatch):
    plugin, api, _, _, _ = session
    a, _, opts, request = await pair(session)
    await api.publish(*request, **opts)
    engine = plugin.initializer.memory_engine
    original = engine.search_memories

    async def disappear(**args):
        one = [m for m in await original(**args) if m.doc_id == a]
        assert one
        async with engine._write_transaction() as db:
            await db.execute("DELETE FROM documents WHERE id=?", (a,))
        return one

    monkeypatch.setattr(engine, "search_memories", disappear)
    result = await injected(plugin)
    assert FIRST not in result and SPARE not in result


@pytest.mark.asyncio
async def test_history_with_missing_link_table_cannot_rebind_sources(session):
    plugin, api, _, _, _ = session
    _, _, opts, request = await pair(session)
    await api.publish(*request, **opts)
    async with plugin.initializer.memory_engine._write_transaction() as db:
        await db.execute("DROP TABLE organize_atom_refs")
    assert FIRST not in await injected(plugin)
    with pytest.raises(ValueError, match="Missing atom"):
        await api.pending(**opts)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
async def test_undone_parent_with_missing_atom_marker_cannot_expose_its_summary(
    session, legacy
):
    plugin, api, add, _, _ = session
    a, _, opts, request = await pair(session)
    engine = plugin.initializer.memory_engine

    async def drop_marker():
        async with engine._write_transaction() as db:
            await db.execute(
                "UPDATE documents SET metadata=json_remove(metadata, '$.atom_types') WHERE id=?",
                (a,),
            )

    if legacy:
        await drop_marker()
        page = await api.pending(**opts)
        request = (page["revision"], *request[1:])
    batch = await api.publish(*request, **opts)
    if not legacy:
        await drop_marker()
    await add("tea unrelated plain receipt。")
    async with engine._write_transaction() as db:
        if legacy:
            await db.execute(
                "UPDATE memory_atoms SET status='forgotten' WHERE parent_memory_id=?",
                (a,),
            )
        else:
            await db.execute("DELETE FROM memory_atoms WHERE parent_memory_id=?", (a,))
    engine.atom_enabled = not legacy
    page = await api.pending(**opts)
    await api.undo(page["revision"], batch, **opts)
    engine.recall_cache.invalidate()
    result = await injected(plugin)
    assert "unrelated plain receipt" in result
    assert FIRST not in result and "stale parent" not in result and SPARE not in result


@pytest.mark.asyncio
async def test_non_organizable_unselected_source_keeps_native_visibility(session):
    plugin, api, _, _, _ = session
    _, _, opts, request = await pair(session)
    solo = "tea old shop with a private bench。"
    await insert(plugin, solo, participant_identities=[], participants=["Lee"])
    page = await api.pending(**opts)
    assert page["revision"] == request[0] and solo in await injected(plugin)
    batch = await api.publish(*request, **opts)
    assert solo in await injected(plugin)
    await api.undo((await api.pending(**opts))["revision"], batch, **opts)
    assert solo in await injected(plugin)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["persona", "revoke", "expired", "disabled"])
async def test_pending_rechecks_scope_grant_and_facts_after_read(
    session, monkeypatch, change
):
    plugin, api, _, key, _ = session
    _, _, opts, _ = await pair(session)
    engine = plugin.initializer.memory_engine
    start, release = threading.Event(), threading.Event()
    original = organize_atoms._pending

    def paused(*args):
        result = original(*args)
        start.set()
        assert release.wait(8)
        return result

    monkeypatch.setattr(organize_atoms, "_pending", paused)
    pending = asyncio.create_task(api.pending(**opts))
    try:
        assert await asyncio.to_thread(start.wait, 6)
        if change == "persona":
            plugin.config_manager.filtering_settings["use_persona_filtering"] = False
        elif change == "revoke":
            await plugin.page_api.external_handler.get_service().revoke_key(
                key["key"]["id"]
            )
        elif change == "expired":
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE memory_atoms SET expires_at=1 WHERE content=?", (FIRST,)
                )
        else:
            engine.atom_enabled = False
    finally:
        release.set()
    with pytest.raises(PermissionError):
        await pending


@pytest.mark.asyncio
@pytest.mark.parametrize("graph_enabled", [False], indirect=True)
async def test_no_atom_store_offers_no_plain_sources_or_schema_writes(session):
    plugin, api, add, _, opts = session
    engine = plugin.initializer.memory_engine
    assert engine.atom_enabled and engine.atom_store is None
    await add("tea from a single source")
    page = await api.pending(**opts)
    assert page["items"] == [] and page["batch"] == 0
    assert "single source" in await injected(plugin)
    assert not await engine.db_connection.execute_fetchall(organize_store.TABLES)


@pytest.mark.asyncio
async def test_pagination_background_grant_and_invalid_plans(session):
    plugin, api, _, _, _ = session
    a, b, opts, request = await pair(session)
    with (
        test_plugin_recall.event_context(test_plugin_recall.message()),
        pytest.raises(PermissionError),
    ):
        await api.pending(**opts)
    with pytest.raises(PermissionError):
        await api.pending(**(opts | {"origin": OTHER}))
    first = await api.pending(limit=1, **opts)
    second = await api.pending(cursor=first["next"], limit=1, **opts)
    assert [row["id"] for row in first["items"] + second["items"]] == [a, b]
    bad = [
        [[None, [[a, 0], [b, 0], [b, 0]]]],
        [[None, [[a, 0], [b, 0]]], ["standalone", [[a, True]]]],
        [["target", [[a, 0], [a, 1], [b, 0]]]],
        [["standalone", [[a, 0], [b, 0]]]],
    ]
    for groups in bad:
        with pytest.raises(ValueError):
            await api.publish(request[0], "invalid", groups, **opts)
    assert await api.publish(*request, **opts) == 1
    with pytest.raises(ValueError, match="conflict"):
        await api.publish(request[0], request[1], request[2][::-1], **opts)
    with pytest.raises(ValueError, match="pagination"):
        await api.pending(cursor=first["next"], **opts)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["other", "hit", "reuse", "first_publish"])
async def test_first_publication_and_deletion_during_profile_read(
    session, monkeypatch, change
):
    plugin, api, add, _, _ = session
    engine = plugin.initializer.memory_engine
    a, _, opts, request = await pair(session)
    unrelated = await add("tea from another chat", OTHER)
    before = await injected(plugin)
    assert FIRST in before and SECOND in before

    async def during(*_):
        if change == "first_publish":
            await api.publish(*request, **opts)
        elif change == "reuse":
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE documents SET doc_id='new-uuid' WHERE id=?", (a,)
                )
        else:
            assert await engine.delete_memory(unrelated if change == "other" else a)
        return ""

    with monkeypatch.context() as patch:
        patch.setattr(
            plugin.event_handler._memory_recall, "_load_profile_injection_text", during
        )
        result = await injected(plugin)
    assert "another chat" not in result
    if change == "other":
        assert before == result
    else:
        assert FIRST not in result
        if change == "first_publish":
            assert SECOND not in result and FIRST + " " + SECOND in await injected(
                plugin
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["empty", "linked", "undone"])
async def test_other_sessions_do_not_invalidate_a_final_read(
    session, monkeypatch, state
):
    plugin, api, add, _, _ = session
    _, _, opts, request = await pair(session)
    if state != "empty":
        batch = await api.publish(*request, **opts)
        if state == "undone":
            await api.undo((await api.pending(**opts))["revision"], batch, **opts)
    before = await injected(plugin)
    assert FIRST in before and SECOND in before
    start, release = threading.Event(), threading.Event()
    original = atom_event_recall._resolve

    def paused(*args):
        result = original(*args)
        start.set()
        assert release.wait(8)
        return result

    monkeypatch.setattr(atom_event_recall, "_resolve", paused)
    task = asyncio.create_task(injected(plugin))
    try:
        assert await asyncio.to_thread(start.wait, 6)
        await add("tea elsewhere", OTHER)
    finally:
        release.set()
    assert await task == before


@pytest.mark.asyncio
async def test_termination_waits_for_sql_and_rolls_back_inflight_work(
    session, monkeypatch
):
    plugin, api, _, _, _ = session
    _, _, opts, request = await pair(session)
    start, release = threading.Event(), threading.Event()
    original = organize_store.publish

    def pause(*args):
        original(*args)
        start.set()
        assert release.wait(8)

    monkeypatch.setattr(organize_store, "publish", pause)
    task = asyncio.create_task(api.publish(*request, **opts))
    try:
        assert await asyncio.to_thread(start.wait, 6)
        plugin._terminating = True
        drain = asyncio.create_task(plugin._plugin_organize.shutdown())
        await asyncio.sleep(0)
        assert not drain.done()
        with pytest.raises(test_plugin_recall.ServiceUnavailableError):
            await api.pending(**opts)
    finally:
        release.set()
    await drain
    with pytest.raises(PermissionError):
        await task
    plugin._terminating = False
    assert (await api.pending(**opts))["batch"] == 0


@pytest.mark.asyncio
async def test_incompatible_preview_cannot_be_used_by_the_new_service(session):
    plugin, api, _, _, _ = session
    _, _, opts, request = await pair(session)
    async with plugin.initializer.memory_engine._write_transaction() as db:
        await db.execute("CREATE TABLE organize_revisions(scope TEXT)")
    with pytest.raises(ValueError, match="Incompatible"):
        await api.pending(**opts)
    with pytest.raises(ValueError, match="Incompatible"):
        await api.publish(*request, **opts)
    assert FIRST not in await injected(plugin)
