"""Local consolidation on a real LM engine with deterministic test providers."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from astrbot_plugin_livingmemory.core import native_events
from astrbot_plugin_livingmemory.core.memory_scope import adapter_access
from astrbot_plugin_livingmemory.core.retrieval.rrf_fusion import FusedResult
from astrbot_plugin_livingmemory.core.tools.memory_evidence_reader import (
    read_memory_evidence_core,
)
from astrbot_plugin_livingmemory.core.tools.memory_search_tool import MemorySearchTool

from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
service = lab.service
session = lab.session
SCOPE = dict(origin=lab.ORIGIN, persona="tea")
pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def local_manager(session):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    provider = engine.faiss_db.embedding_provider
    provider.livingmemory_offline = True
    host = plugin.initializer.consolidation_manager
    async with host.offline_events(**SCOPE, local_embedding=provider) as maintenance:
        yield maintenance


@pytest_asyncio.fixture
async def case(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    manager = local_manager
    a = await lab.insert(plugin, lab.FIRST, lab.SPARE, time_tags=["2026-12-02"])
    b = await lab.insert(
        plugin,
        lab.SECOND,
        time_tags=["2026-12-05"],
        participant_identities=[dict(sender_id="alice", display_name="LaterName")],
    )
    plugin.config_manager.recall_engine["top_k"] = 5
    await engine.atom_store.reinforce(
        (await engine.atom_store.get_by_parent(a))[0].atom_id
    )
    page = await manager.preview([a, b])
    assert [row["parts"] for row in page["items"]] == [
        [lab.FIRST, lab.SPARE],
        [lab.SECOND],
    ]
    plan = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    args = ([a, b], page["revision"], "test-id", plan)
    return plugin, engine, manager, args


async def facts(engine):
    return [
        tuple(row)
        for row in await engine.db_connection.execute_fetchall(
            "SELECT id,parent_memory_id,status,expires_at,reinforcement_count FROM memory_atoms ORDER BY id"
        )
    ]


async def active(engine):
    rows = await engine.list_memories_page(page=1, page_size=50, status="active")
    return {i["id"] for i in rows["items"]}


async def test_switch_moves_facts_instead_of_recreating_them(case):
    plugin, engine, mgr, args = case
    a, b = args[0]
    before = await facts(engine)
    assert before[0][-1] == 1
    await lab.injected(plugin)
    receipt = await mgr.merge(*args)
    assert receipt == await mgr.merge(*args)
    x, rest = receipt["ids"]
    assert await active(engine) == {x, rest}
    assert await facts(engine) == [
        (row[0], dest, *row[2:]) for row, dest in zip(before, (x, rest, x), strict=True)
    ]
    assert not await engine.restore_memory(a)
    found = await lab.injected(plugin)
    for snippet in (lab.FIRST, lab.SECOND, lab.SPARE):
        assert found.count(snippet) == 1
    assert "stale parent" not in found
    assert "2026-12-02" in found and "2026-12-05" in found
    results = await engine.search_memories(
        "tea rehearsal", k=5, session_id=lab.ORIGIN, persona_id="tea"
    )
    assert {r.doc_id for r in results} == {x, rest}
    assert not await engine.search_memories(
        "tea rehearsal", k=5, session_id=lab.OTHER, persona_id="tea"
    )
    undone = await mgr.undo(receipt["batch"])
    assert undone["undone"] and await active(engine) == {a, b}
    assert await facts(engine) == before
    assert not await engine.restore_memory(x)
    assert await mgr.merge(*args) == undone
    assert await mgr.undo(receipt["batch"]) == undone
    assert await active(engine) == {a, b}
    with pytest.raises(ValueError):
        await mgr.merge(*args[:3], [])


async def test_reject_invalid_or_changed_sources_and_bound_grants(case, session):
    plugin, engine, mgr, args = case
    a, b = args[0]
    c = await lab.insert(plugin, "another sender", origin=lab.OTHER)
    d = await lab.insert(plugin, "another persona", persona="coffee")
    for invalid in ([a, c], [a, d], [a, a]):
        with pytest.raises(ValueError):
            await mgr.preview(invalid)
    with pytest.raises(ValueError):
        await mgr.merge(*args[:3], [args[-1][0]])
    with pytest.raises(ValueError):
        await mgr.merge(*args[:3], [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 0]]]])
    with pytest.raises(ValueError):
        await mgr.merge(*args[:3], [[None, [[a, 0], [b, 0], [c, 0]]]])
    public, opts = session[1], session[4]
    page = await public.pending(**opts)
    await public.publish(page["revision"], "existing-links", args[-1], **opts)
    with pytest.raises(ValueError):
        await mgr.merge(*args)
    assert await active(engine) == {a, b, c, d}


async def test_stale_plan_and_no_resurrection_on_undo(case):
    plugin, engine, mgr, args = case
    a, b = args[0]
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET status='forgotten' WHERE content=?", (lab.SPARE,)
        )
    with pytest.raises(ValueError):
        await mgr.merge(*args)
    page = await mgr.preview([a, b])
    assert page["items"][0]["parts"] == [lab.FIRST]
    receipt = await mgr.merge([a, b], page["revision"], "live", [args[-1][0]])
    assert lab.SECOND in await lab.injected(plugin)
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=1 WHERE content=?", (lab.SECOND,)
        )
    text = await lab.injected(plugin)
    assert lab.FIRST in text and "2026-12-05" not in text
    hits = await engine.search_memories(
        "tea rehearsal", k=5, session_id=lab.ORIGIN, persona_id="tea"
    )
    assert hits[0].metadata["participant_identities"] == [
        dict(sender_id="alice", display_name="Lee")
    ]
    assert hits[0].metadata["consolidated_from"] == [a]
    assert "LaterName" not in text
    assert all(s not in text for s in (lab.SECOND, lab.SPARE, "stale parent"))
    engine.atom_enabled = False
    assert lab.FIRST not in await lab.injected(plugin)
    engine.atom_enabled = True
    await mgr.undo(receipt["batch"])
    text = await lab.injected(plugin)
    assert lab.FIRST in text and all(
        s not in text for s in (lab.SECOND, lab.SPARE, "stale parent")
    )
    engine.atom_enabled = False
    assert lab.FIRST not in await lab.injected(plugin)


async def test_undo_search_and_tool_never_replay_stale_summary_or_transcript(
    session, local_manager
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    mgr = local_manager
    text, meta = lab.build_storage_format(
        "", dict(summary=lab.SPARE, key_facts=[lab.FIRST, lab.SPARE]), False
    )
    meta.update(
        source_session_id=lab.ORIGIN,
        persona_summary=lab.SPARE,
        canonical_summary=lab.SPARE,
        topics=["rehearsal", lab.SPARE, "unverified topic"],
    )
    a = await engine.add_memory(
        text,
        lab.ORIGIN,
        persona_id="tea",
        metadata=meta,
        source_messages=[{"role": "user", "content": lab.SPARE}],
    )
    b = await lab.insert(plugin, lab.SECOND)
    tool = MemorySearchTool(
        context=plugin.context,
        config_manager=plugin.config_manager,
        memory_engine=engine,
    )
    event = lab._Event(lab.ORIGIN)
    event.sender_id = "alice"
    wrapper = SimpleNamespace(context=SimpleNamespace(event=event))

    async def query():
        raw = await tool.call(wrapper, query="tea rehearsal", include_source=True)
        return next(r for r in json.loads(raw)["results"] if r["id"] == a)

    assert (await query())["source_messages"][0]["content"] == lab.SPARE
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET status='forgotten' WHERE content=?", (lab.SPARE,)
        )
    page = await mgr.preview([a, b])
    receipt = await mgr.merge(
        [a, b], page["revision"], "tool", [[None, [[a, 0], [b, 0]]]]
    )
    await mgr.undo(receipt["batch"])
    hits = await engine.search_memories(
        "tea rehearsal", k=5, session_id=lab.ORIGIN, persona_id="tea"
    )
    hit = next(r for r in hits if r.doc_id == a)
    assert hit.content == lab.FIRST and lab.SPARE not in repr(hit.metadata)
    assert hit.metadata.get("topics") == ["rehearsal"]
    result = await query()
    assert result["content"] == lab.FIRST and "source_messages" not in result
    assert (await engine.get_memory_source(a))[0]["content"] == lab.SPARE


async def test_managed_recall_requires_the_primary_chat_and_persona(
    session, local_manager, monkeypatch
):
    from astrbot_plugin_livingmemory.core.managers import memory_engine_agentic

    plugin = session[0]
    engine = plugin.initializer.memory_engine
    who = dict(sender_id="alice", identity_key="host:alice", display_name="Lee")
    a, b = [
        await lab.insert(plugin, part, participant_identities=[who])
        for part in (lab.FIRST, lab.SECOND)
    ]
    page = await local_manager.preview([a, b])
    receipt = await local_manager.merge(
        [a, b], page["revision"], "scoped", [[None, [[a, 0], [b, 0]]]]
    )

    def unexpected_access(*_):
        pytest.fail("Access recorded outside the original private scope")

    monkeypatch.setattr(engine, "_update_access_times_internal", unexpected_access)
    scan_limit = memory_engine_agentic._SCAN_LIMIT

    async def check(key, origin, persona, extra, allowed):
        # One hidden row fills the scan window. Its ID and timestamp must
        # not become a cursor for a caller outside the original scope.
        monkeypatch.setattr(
            memory_engine_agentic, "_SCAN_LIMIT", scan_limit if allowed else 1
        )
        opts = dict(
            session_id=origin,
            persona_id=persona,
            extra_scopes=extra,
            track_access=not allowed,
        )
        previous = await engine.recall_previous_hit(key, origin, extra, persona)
        hits = await engine.search_memories("tea rehearsal", **opts)
        for rows in (previous, hits):
            assert (key in {r.doc_id for r in rows}) == allowed
        for target in ("conversation", "current_speaker"):
            result = await engine.search_memories_agentic(
                target=target,
                query="tea rehearsal" if target == "conversation" else "",
                identity_key=who["identity_key"],
                **opts,
            )
            assert result.status in ("success", "no_candidates")
            assert (key in {r.doc_id for r in result.results}) == allowed
            if target == "current_speaker" and not allowed:
                assert not result.next_cursor and not result.has_more
        detail = await read_memory_evidence_core(
            memory_engine=engine,
            memory_id=key,
            include_source=True,
            recall_session_id=origin,
            recall_persona_id=persona,
            extra_scopes=extra,
        )
        if allowed:
            assert detail["status"] == "success" and lab.FIRST in detail["facts"]
            assert not detail["source_messages"]
        else:
            assert detail == {"memory_id": key, "status": "not_found"}

    for key in (receipt["ids"][0], a):
        if key == a:
            await local_manager.undo(receipt["batch"])
        await check(key, lab.ORIGIN, "tea", [], True)
        for origin, persona, extra in (
            (lab.ORIGIN, None, []),
            (None, "tea", []),
            (None, None, []),
            (lab.ORIGIN, "coffee", []),
            (lab.OTHER, "tea", [lab.ORIGIN]),
            ([lab.OTHER, lab.ORIGIN], "tea", []),
            (None, "tea", [lab.ORIGIN]),
        ):
            await check(key, origin, persona, extra, False)
        await check(key, lab.ORIGIN, "tea", [], True)


async def test_removed_source_suppresses_derived_hit_and_refuses_undo(case):
    plugin, engine, mgr, args = case
    receipt = await mgr.merge(*args)
    assert lab.SECOND in await lab.injected(plugin)
    assert not await engine.delete_memory(args[0][1])
    # Simulate losing the row outside the guarded native deletion paths.
    async with engine._write_transaction() as db:
        await db.execute("DELETE FROM documents WHERE id=?", (args[0][1],))
    engine._invalidate_search_cache()
    assert lab.SECOND not in await lab.injected(plugin)
    with pytest.raises(ValueError):
        await mgr.undo(receipt["batch"])


async def test_maintenance_is_local_explicit_scoped_and_revocable(session, monkeypatch):
    plugin, public = session[:2]
    manager = plugin.initializer.consolidation_manager
    engine = plugin.initializer.memory_engine
    provider = engine.faiss_db.embedding_provider
    ids = [await lab.insert(plugin, s) for s in (lab.FIRST, lab.SECOND)]

    def open_scope(origin=lab.ORIGIN, persona="tea"):
        return manager.offline_events(
            origin=origin, persona=persona, local_embedding=provider
        )

    assert not hasattr(public, "offline_events")
    with pytest.raises(PermissionError):
        async with open_scope():
            pytest.fail("Provider has not opted into offline operation")
    provider.livingmemory_offline = True
    for field, value in (
        ("memory_scope_mode", "global"),
        ("use_persona_filtering", False),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(plugin.config_manager.filtering_settings, field, value)
            with pytest.raises(PermissionError):
                async with open_scope():
                    pytest.fail("Scope isolation disabled")
    with (
        adapter_access(plugin.config_manager, "host", write=True),
        pytest.raises(PermissionError),
    ):
        async with open_scope():
            pytest.fail("Request context admitted")
    with pytest.raises(PermissionError):
        async with open_scope("host:GroupMessage:alice"):
            pytest.fail("Group admitted")
    with pytest.raises(PermissionError):
        await open_scope().preview(ids)

    async with open_scope() as events:
        with pytest.raises(RuntimeError):
            async with open_scope():
                pytest.fail("Concurrent session admitted")
        page = await events.preview(ids)
        args = ids, page["revision"], "local", [[None, [[ids[0], 0], [ids[1], 0]]]]
        with monkeypatch.context() as patch:
            patch.setattr(engine.graph_vector_db, "embedding_provider", object())
            with pytest.raises(PermissionError):
                await events.merge(*args)
        with monkeypatch.context() as patch:
            patch.setattr(engine.hybrid_retriever, "rerank_enabled", True)
            with pytest.raises(PermissionError):
                await events.merge(*args)
        assert await active(engine) == set(ids)
        result = await events.merge(*args)
    with pytest.raises(PermissionError):
        await events.undo(result["batch"])
    for scope in (open_scope(lab.OTHER), open_scope(persona="coffee")):
        async with scope:
            with pytest.raises(ValueError):
                await scope.undo(result["batch"])
    async with open_scope() as owner:
        assert (await owner.undo(result["batch"]))["undone"]


async def test_legacy_maintenance_and_rerank_cannot_consume_the_batch(
    case, monkeypatch
):
    plugin, engine, events, args = case
    receipt = await events.merge(*args)
    x, remainder = receipt["ids"]
    original = await indexes(engine)
    ids = args[0] + receipt["ids"]
    assert await engine.archive_memories(ids) == 0
    assert await engine.batch_delete_memories(ids) == 0
    assert await engine.cleanup_old_memories(0, 1.0) == 0
    assert not await engine.update_memory(x, {"content": "replacement"})
    assert not await engine.merge_duplicate_memory(x, content="extra", importance=0.5)
    assert not await engine.mark_memories_superseded([x], remainder)
    assert not await engine.get_consolidation_candidates(1.0, 1e12)
    with pytest.raises(ValueError):
        await plugin.initializer.consolidation_manager.merge_selected([x, remainder])
    assert await indexes(engine) == original
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET status='forgotten', expires_at=1 WHERE content=?",
            (lab.SECOND,),
        )
    assert await engine.atom_store.cleanup_forgotten(0) == 0
    assert lab.SECOND not in await lab.injected(plugin)

    def no_provider():
        pytest.fail("Attempted to rerank a raw event")

    retriever = engine.hybrid_retriever
    monkeypatch.setattr(retriever, "rerank_provider_resolver", no_provider)
    raw = await engine.get_memory(x)
    hit = FusedResult(x, 1.0, None, None, raw["text"], raw["metadata"])
    assert await retriever._apply_rerank("query", [hit], 1) == [hit]
    assert (await events.undo(receipt["batch"]))["undone"]
    assert await engine.atom_store.cleanup_forgotten(0) == 1
    assert lab.SECOND not in await lab.injected(plugin)


async def test_rebuild_guard_covers_startup_and_lifts_after_undo(case, monkeypatch):
    plugin, engine, events, args = case
    init = plugin.initializer
    receipt = await events.merge(*args)
    await events.close()
    before = await indexes(engine)

    async def changed():
        return True

    monkeypatch.setattr(init.index_validator, "provider_fingerprint_changed", changed)
    await init._run_index_maintenance()
    status = init.index_maintenance_status
    assert status["state"] == "failed" and "事件" in status["message"]
    with pytest.raises(native_events.RebuildBlocked):
        await engine.rebuild_graph_index()
    assert before == await indexes(engine)
    async with init.consolidation_manager.offline_events(
        **SCOPE, local_embedding=engine.faiss_db.embedding_provider
    ) as restored:
        assert (await restored.undo(receipt["batch"]))["undone"]
    engine.config.update(
        index_rebuild_request_delay_seconds=0, index_rebuild_batch_delay_seconds=0
    )
    report = await init.index_validator.rebuild_indexes(engine, force_full_vector=True)
    assert report["success"] and not report["partial"]
    assert (await engine.rebuild_graph_index())["rebuilt"] == 2
    assert await active(engine) == set(args[0])


@pytest.mark.parametrize("stop_engine", [False, True])
async def test_stopping_maintenance_drains_the_write_and_denies_late_calls(
    case, monkeypatch, stop_engine
):
    _, engine, events, args = case
    entered, resume = asyncio.Event(), asyncio.Event()
    original = engine.add_memory

    async def delayed(*a, **kw):
        entered.set()
        await resume.wait()
        return await original(*a, **kw)

    monkeypatch.setattr(engine, "add_memory", delayed)
    job = asyncio.create_task(events.merge(*args))
    await asyncio.wait_for(entered.wait(), 5)
    closing = asyncio.create_task(engine.close() if stop_engine else events.close())
    await asyncio.sleep(0)
    assert not closing.done()
    resume.set()
    result = await asyncio.wait_for(job, 5)
    await asyncio.wait_for(closing, 5)
    if stop_engine:
        assert engine.db_connection is None
        assert (
            native_events.transaction(
                engine.db_path,
                lambda db: native_events.receipt(
                    db.execute(
                        "SELECT * FROM livingmemory_event_merges WHERE batch=?",
                        (result["batch"],),
                    ).fetchone()
                ),
            )
            == result
        )
    else:
        assert set(result["ids"]) == await active(engine)
    with pytest.raises(PermissionError):
        await events.merge(*args)


async def indexes(engine):
    from astrbot_plugin_livingmemory.core.validators.index_maintenance import (
        IndexValidator,
    )

    async def values(sql):
        return {tuple(row) for row in await engine.db_connection.execute_fetchall(sql)}

    return (
        await values("SELECT doc_id FROM livingmemory_memories_fts"),
        await values("SELECT id,source_memory_id,vector_doc_id FROM graph_entries"),
        await values("SELECT entry_id FROM livingmemory_graph_entries_fts"),
        IndexValidator._get_ids_from_index(engine.faiss_db.embedding_storage.index),
        IndexValidator._get_ids_from_index(
            engine.graph_vector_db.embedding_storage.index
        ),
        await engine.graph_memory_manager.graph_vector_retriever.list_all_document_ids(),
    )


@pytest.mark.parametrize(
    "interruption", ["before_graph", "after_graph_sql", "false_success"]
)
async def test_retired_index_cleanup_after_commit_is_retryable(
    case, monkeypatch, interruption
):
    plugin, engine, mgr, args = case
    other = await lab.insert(plugin, "tea kettle belongs to the library")
    baseline = await indexes(engine)
    before = await facts(engine)
    result = await mgr.merge(*args)
    assert await indexes(engine) != baseline
    graph = engine.graph_memory_manager

    async def fail(*_):
        if interruption == "false_success":
            return True
        raise OSError("interrupt index cleanup")

    with monkeypatch.context() as patch:
        if interruption == "after_graph_sql":
            patch.setattr(graph.graph_vector_retriever, "delete_entries_batch", fail)
        else:
            patch.setattr(graph, "batch_delete_memories", fail)
        pending = await mgr.undo(result["batch"])
        assert pending["undone"] and pending["cleanup_pending"]
    assert await active(engine) == {*args[0], other}
    assert await facts(engine) == before
    assert await mgr.merge(*args) == pending

    def must_not_move(*_):
        raise AssertionError("ownership already restored")

    monkeypatch.setattr(native_events, "_move", must_not_move)
    done = await mgr.undo(result["batch"])
    assert done == {**result, "undone": True}
    assert await indexes(engine) == baseline
    assert await facts(engine) == before


@pytest.mark.parametrize("field", ["text", "doc_id"])
async def test_changed_content_or_identifier_blocks_cleanup_retry(
    case, monkeypatch, field
):
    _, engine, mgr, args = case
    result = await mgr.merge(*args)
    x = result["ids"][0]

    async def stop(*_):
        return False

    with monkeypatch.context() as patch:
        patch.setattr(engine.graph_memory_manager, "batch_delete_memories", stop)
        pending = await mgr.undo(result["batch"])
    assert pending["cleanup_pending"]
    before = await indexes(engine)
    async with engine._write_transaction() as db:
        await db.execute(f"UPDATE documents SET {field}='unrelated' WHERE id=?", (x,))
    assert await mgr.undo(result["batch"]) == pending
    assert await indexes(engine) == before
    assert await active(engine) == set(args[0])


async def test_undo_refuses_changed_document_body_before_moving_any_atom(case):
    _, engine, mgr, args = case
    result = await mgr.merge(*args)
    before = await facts(engine)
    async with engine._write_transaction() as db:
        await db.execute("UPDATE documents SET text='reused' WHERE id=?", (args[0][0],))
    with pytest.raises(ValueError, match="Changed event text"):
        await mgr.undo(result["batch"])
    assert await facts(engine) == before
    assert await active(engine) == set(result["ids"])


async def test_transaction_failure_keeps_sources_and_retry_is_idempotent(
    case, monkeypatch
):
    plugin, engine, mgr, args = case
    before = await facts(engine)
    move = native_events._move

    def interrupt(*params):
        move(*params)
        raise RuntimeError("rollback")

    with monkeypatch.context() as patch:
        patch.setattr(native_events, "_move", interrupt)
        with pytest.raises(RuntimeError, match="rollback"):
            await mgr.merge(*args)
    assert await active(engine) == set(args[0])
    assert await facts(engine) == before
    first, second = await asyncio.gather(mgr.merge(*args), mgr.merge(*args))
    assert first == second
    assert await active(engine) == set(first["ids"])
    assert lab.SECOND in await lab.injected(plugin)


async def test_lost_response_and_reverse_order_undo(case, monkeypatch):
    plugin, engine, mgr, args = case
    transaction = native_events.transaction

    def lost(*a, **kw):
        result = transaction(*a, **kw)
        if kw.get("write") and isinstance(result, dict) and "batch" in result:
            raise TimeoutError("lost response after commit")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(native_events, "transaction", lost)
        with pytest.raises(TimeoutError, match="after commit"):
            await mgr.merge(*args)
    assert (await mgr.recover())["status"] == "clean"
    first = await mgr.merge(*args)
    assert await active(engine) == set(first["ids"])
    c = await lab.insert(plugin, "The puppet show is at the lake.")
    d = await lab.insert(plugin, "Bring the puppet booth key.")
    page = await mgr.preview([c, d])
    second = await mgr.merge(
        [c, d], page["revision"], "second", [[None, [[c, 0], [d, 0]]]]
    )
    with pytest.raises(ValueError, match="latest"):
        await mgr.undo(first["batch"])
    await mgr.undo(second["batch"])
    await mgr.undo(first["batch"])
    assert await active(engine) == {*args[0], c, d}


async def test_changed_during_staging_discards_all_new_rows(case, monkeypatch):
    _, engine, mgr, args = case
    original = engine.add_memory
    written = []

    async def write(*a, **kw):
        key = await original(*a, **kw)
        written.append(key)
        if len(written) == 1:
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE memory_atoms SET status='forgotten' WHERE content=?",
                    (lab.SECOND,),
                )
        return key

    monkeypatch.setattr(engine, "add_memory", write)
    with pytest.raises(ValueError):
        await mgr.merge(*args)
    assert len(written) == 2 and await active(engine) == set(args[0])
    for key in written:
        assert await engine.get_memory(key) is None


async def test_crash_before_receipt_never_exposes_or_duplicates_staging(
    case, monkeypatch
):
    plugin, engine, mgr, args = case
    original = engine.add_memory
    staged = []

    async def interrupted(*a, **kw):
        staged.append(await original(*a, **kw))
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(engine, "add_memory", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await mgr.merge(*args)
    assert len(staged) == 1 and not await engine.restore_memory(staged[0])
    assert await active(engine) == set(args[0])
    with pytest.raises(ValueError, match="staging"):
        await mgr.merge(*args)
    assert (await lab.injected(plugin)).count(lab.FIRST) == 1
