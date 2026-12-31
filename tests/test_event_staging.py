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
    index = graph.index_memory

    async def fail(*a, **kw):
        raise RuntimeError("interrupted")

    async def skip(*a, **kw):
        return None

    async def lost(*a, **kw):
        await add_vector(*a, **kw)
        raise RuntimeError("lost vector reply")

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
    assert (await api.undo(result["batch"]))["undone"]
    assert before == (await lab.indexes(engine), await lab.facts(engine))


@pytest.mark.parametrize(
    "failure",
    [
        "returns_false",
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
