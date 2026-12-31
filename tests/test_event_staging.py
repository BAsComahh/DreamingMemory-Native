"""Real plugin stores with disposable local embeddings and synthetic faults."""

import asyncio
import json

import pytest

from tests import test_native_events as lab

graph_enabled = lab.graph_enabled
service = lab.service
session = lab.session
local_manager = lab.local_manager
case = lab.case
pytestmark = pytest.mark.asyncio


async def _stages(engine):
    return await engine.db_connection.execute_fetchall(
        "SELECT memory_id,uid,cleanup FROM livingmemory_event_stages ORDER BY rowid"
    )


@pytest.mark.parametrize("outcome", ["undo", "rollback"])
async def test_same_fact_in_another_scope_never_inherits_the_event_summary(
    case, monkeypatch, outcome
):
    plugin, engine, api, args = case
    await lab.lab.insert(plugin, lab.lab.FIRST, origin=lab.lab.OTHER)
    store = engine.graph_memory_manager.graph_store

    async def other():
        return (await store.get_full_graph_snapshot(lab.lab.OTHER, "tea"))["nodes"]

    before = await other()
    assert before and lab.lab.SECOND not in json.dumps(before)
    if outcome == "rollback":

        async def lost(*a, **kw):
            raise RuntimeError("lost response")

        monkeypatch.setattr(engine, "get_memory_record", lost)
        with pytest.raises(RuntimeError):
            await api.merge(*args)
    else:
        receipt = await api.merge(*args)
        during = await other()
        assert (await api.undo(receipt["batch"]))["undone"]
        assert during == before
    assert await other() == before


@pytest.mark.parametrize(
    "fault",
    [
        "read",
        "graph_sql",
        "graph_vector",
        "graph_link",
        "silent_link",
        "no_graph",
        "graph_fts",
        "graph_faiss",
        "after_graph_vector",
        "bm25",
        "after_bm25_commit",
    ],
)
async def test_partial_write_never_publishes_and_retry_is_clean(
    case, monkeypatch, fault
):
    _, engine, api, args = case
    before = await lab.indexes(engine), await lab.facts(engine)
    graph = engine.graph_memory_manager
    store = graph.graph_store
    vectors = graph.graph_vector_retriever
    add_vector = vectors.add_memory_entries
    add_bm25 = engine.bm25_retriever.add_document
    index = graph.index_memory

    async def fail(*a, **kw):
        raise RuntimeError("interrupted")

    async def skip(*a, **kw):
        return None

    async def lost(*a, **kw):
        await add_vector(*a, **kw)
        raise RuntimeError("lost vector reply")

    async def after_commit(*a, **kw):
        await add_bm25(*a, **kw)
        raise RuntimeError("lost full-text reply")

    async def partial(key, *a, **kw):
        await index(key, *a, **kw)
        if fault == "graph_fts":
            async with engine._write_transaction() as db:
                await db.execute(
                    "DELETE FROM livingmemory_graph_entries_fts WHERE entry_id IN (SELECT id FROM graph_entries WHERE source_memory_id=?)",
                    (key,),
                )
        else:
            rows = await engine.db_connection.execute_fetchall(
                "SELECT vector_doc_id FROM graph_entries WHERE source_memory_id=? AND vector_doc_id IS NOT NULL",
                (key,),
            )
            await engine.graph_vector_db.embedding_storage.delete([rows[0][0]])
        return True

    points = {
        "read": (engine, "get_memory_record", skip),
        "graph_sql": (store, "replace_memory_graph", fail),
        "graph_vector": (vectors, "add_memory_entries", fail),
        "graph_link": (store, "update_entry_vector_doc_ids", fail),
        "silent_link": (store, "update_entry_vector_doc_ids", skip),
        "no_graph": (graph, "index_memory", skip),
        "graph_fts": (graph, "index_memory", partial),
        "graph_faiss": (graph, "index_memory", partial),
        "after_graph_vector": (vectors, "add_memory_entries", lost),
        "bm25": (engine.bm25_retriever, "add_document", fail),
        "after_bm25_commit": (engine.bm25_retriever, "add_document", after_commit),
    }
    with monkeypatch.context() as patch:
        patch.setattr(*points[fault])
        with pytest.raises((RuntimeError, ValueError)):
            await api.merge(*args)
    assert not await _stages(engine)
    assert await lab.active(engine) == set(args[0])
    assert before == (await lab.indexes(engine), await lab.facts(engine))
    result = await api.merge(*args)
    assert result == await api.merge(*args)
    assert (await api.recover())["status"] == "clean"
    assert await lab.active(engine) == set(result["ids"])
    assert await api.undo(result["batch"]) == {**result, "undone": True}
    assert before == (await lab.indexes(engine), await lab.facts(engine))


@pytest.mark.parametrize(
    "failure",
    [
        "returns_false",
        "silent_full_text",
        "silent_delete",
        "after_graph_sql",
        "after_graph_document",
        "after_primary_document",
    ],
)
async def test_cleanup_resumes_from_recorded_identity(case, monkeypatch, failure):
    plugin, engine, api, args = case
    before = await lab.indexes(engine)
    graph = engine.graph_memory_manager.graph_store
    primary = engine.faiss_db.document_storage
    vector = engine.graph_vector_db.document_storage

    async def skip(*a, **kw):
        return False

    with monkeypatch.context() as patch:
        patch.setattr(engine, "get_memory_record", skip)
        if failure == "returns_false":
            patch.setattr(engine.bm25_retriever, "delete_document", skip)
        elif failure == "silent_full_text":

            async def false_success(*a, **kw):
                return True

            patch.setattr(engine.bm25_retriever, "delete_document", false_success)
        elif failure == "silent_delete":
            patch.setattr(primary, "delete_document_by_doc_id", skip)
        else:
            store, method = {
                "after_graph_sql": (graph, "delete_memory"),
                "after_graph_document": (vector, "delete_document_by_doc_id"),
                "after_primary_document": (primary, "delete_document_by_doc_id"),
            }[failure]
            original = getattr(store, method)

            async def stop(*a, **kw):
                await original(*a, **kw)
                raise asyncio.CancelledError

            patch.setattr(store, method, stop)
        with pytest.raises((RuntimeError, asyncio.CancelledError)):
            await api.merge(*args)
    stages = await _stages(engine)
    key, uid, saved = stages[0]
    assert uid and json.loads(saved)["vector"][1]
    assert await lab.active(engine) == set(args[0])
    assert not await engine.delete_memory(key)
    assert not await engine.batch_delete_memories([key])
    await api.close()
    with pytest.raises(lab.native_events.RebuildBlocked):
        await engine.rebuild_graph_index()
    host = plugin.initializer.consolidation_manager
    async with host.offline_events(
        origin=lab.SCOPE["origin"],
        persona="wrong",
        local_embedding=engine.faiss_db.embedding_provider,
    ) as other:
        assert await other.recover() == {"status": "clean", "cleared": 0}
    async with host.offline_events(
        **lab.SCOPE, local_embedding=engine.faiss_db.embedding_provider
    ) as reopened:
        assert (await reopened.recover())["cleared"] == 2
        assert not await _stages(engine)
        assert await lab.indexes(engine) == before
        assert (await reopened.merge(*args))["ids"]


@pytest.mark.parametrize(
    "change", ["doc_id", "text", "status", "scope", "vector_owner"]
)
async def test_interrupted_insert_will_not_delete_reused_identity(
    case, monkeypatch, change
):
    _, engine, api, args = case
    original = engine.add_memory

    async def lost(*a, **kw):
        await original(*a, **kw)
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(engine, "add_memory", lost)
        with pytest.raises(asyncio.CancelledError):
            await api.merge(*args)
    key = (await _stages(engine))[0][0]
    if change == "vector_owner":
        graph = engine.graph_memory_manager.graph_vector_retriever
        gid = (
            await engine.db_connection.execute_fetchall(
                "SELECT vector_doc_id FROM graph_entries WHERE source_memory_id=? AND vector_doc_id IS NOT NULL",
                (key,),
            )
        )[0][0]
        await graph.update_metadata(gid, {"source_memory_id": args[0][0]})
    else:
        assignment = {
            "doc_id": "doc_id='reused'",
            "text": "text='replaced'",
            "status": "metadata=json_set(metadata,'$.status','active')",
            "scope": "metadata=json_set(metadata,'$.persona_id','other')",
        }[change]
        async with engine._write_transaction() as db:
            await db.execute(f"UPDATE documents SET {assignment} WHERE id=?", (key,))
    before = await lab.indexes(engine)
    with pytest.raises(ValueError):
        await api.recover()
    assert await lab.indexes(engine) == before
    assert len(await _stages(engine)) == 2


async def test_event_graph_embeds_tail_once(case):
    _, engine, api, args = case
    receipt = await api.merge(*args)
    docs = await engine.graph_vector_db.document_storage.get_documents(
        metadata_filters={"source_memory_id": receipt["ids"][0]}, limit=None
    )
    assert len(docs) == 1 and docs[0]["text"] == f"{lab.lab.FIRST} {lab.lab.SECOND}"
    assert json.loads(docs[0]["metadata"])["graph_entry_count"] >= 2


async def test_legacy_shared_node_with_foreign_summary_rejects_staging(case):
    _, engine, api, args = case
    async with engine._write_transaction() as db:
        cursor = await db.execute(
            "UPDATE graph_nodes SET metadata=json_object('summary','foreign note') WHERE node_type='fact'"
        )
        assert cursor.rowcount > 0
    before = await lab.indexes(engine)
    with pytest.raises(ValueError, match="already contains"):
        await api.merge(*args)
    assert not await _stages(engine)
    assert await lab.indexes(engine) == before


@pytest.mark.parametrize("prefix", ["", "document: "])
async def test_failed_graph_insert_keeps_uuid_until_delete_really_succeeds(
    case, monkeypatch, prefix
):
    _, engine, api, args = case
    before = await lab.indexes(engine)
    graph = engine.graph_memory_manager.graph_vector_retriever
    store = engine.graph_vector_db.embedding_storage

    def late(write):
        async def fault(*a, **kw):
            await write(*a, **kw)
            raise RuntimeError("write returned late")

        return fault

    async def blocked(*a, **kw):
        raise RuntimeError("delete unavailable")

    with monkeypatch.context() as patch:
        patch.setitem(graph.config, "embedding_doc_prefix", prefix)
        for method in ["insert_batch", "insert"]:
            patch.setattr(store, method, late(getattr(store, method)))
        patch.setattr(store, "delete", blocked)
        with pytest.raises(RuntimeError, match="cleanup pending"):
            await api.merge(*args)
    assert len(await _stages(engine)) == 2
    assert (await api.recover())["status"] == "recovered"
    assert await lab.indexes(engine) == before


async def test_pending_scope_blocks_other_planner_without_burning_its_attempt(
    case, monkeypatch
):
    from tests import test_dream_once as once

    plugin, engine, api, args = case
    await once.w.activity(
        plugin.initializer.conversation_manager.store, once.w.THREE - once.w.QUIET
    )
    for n in range(11):
        await lab.lab.insert(plugin, f"other ticket {n}", persona="other")
    original = engine.add_memory

    async def lost(*a, **kw):
        await original(*a, **kw)
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(engine, "add_memory", lost)
        with pytest.raises(asyncio.CancelledError):
            await api.merge(*args)
    await api.close()
    planner = once.Local(once.LINK)

    def open_handle(persona):
        return plugin.initializer.consolidation_manager.offline_events(
            origin=lab.SCOPE["origin"],
            persona=persona,
            local_embedding=engine.faiss_db.embedding_provider,
        )

    async with open_handle("other") as other:
        assert (await once.once(other, planner)) == {"status": "maintenance"}
        assert not planner.calls and (await other.recover())["cleared"] == 0
    async with open_handle("tea") as restored:
        assert (await restored.recover())["cleared"] == 2
    async with open_handle("other") as other:
        assert (await once.once(other, planner))["status"] == "merged"
        assert len(planner.calls) == 1
