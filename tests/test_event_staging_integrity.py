"""Interrupt the real offline host at graph ownership boundaries."""

import pytest

from tests import test_event_staging as staging

lab = staging.lab
graph_enabled = lab.graph_enabled
service = lab.service
session = lab.session
local_manager = lab.local_manager
case = lab.case
pytestmark = pytest.mark.asyncio


async def test_recheck_host_after_sql_before_calling_graph_provider(case, monkeypatch):
    _, engine, api, args = case
    store = engine.graph_memory_manager.graph_store
    write = store.replace_memory_graph
    calls = []

    class Replacement:
        livingmemory_offline = True

        async def get_embedding(self, content):
            calls.append(content)
            raise RuntimeError("should not be contacted")

    async def swapped(*a, **kw):
        result = await write(*a, **kw)
        monkeypatch.setattr(engine.graph_vector_db, "embedding_provider", Replacement())
        return result

    provider = engine.graph_vector_db.embedding_provider
    before = await lab.indexes(engine)
    monkeypatch.setattr(store, "replace_memory_graph", swapped)
    with pytest.raises((PermissionError, RuntimeError)):
        await api.merge(*args)
    assert not calls
    monkeypatch.setattr(engine.graph_vector_db, "embedding_provider", provider)
    await api.recover()
    assert await lab.indexes(engine) == before
    assert await lab.active(engine) == set(args[0])


async def test_incomplete_node_links_do_not_publish(case, monkeypatch):
    _, engine, api, args = case
    graph = engine.graph_memory_manager
    index = graph.index_memory
    before = await lab.indexes(engine)

    async def missing_links(key, *a, **kw):
        result = await index(key, *a, **kw)
        async with engine._write_transaction() as db:
            await db.execute(
                "DELETE FROM graph_entry_nodes WHERE entry_id IN "
                "(SELECT id FROM graph_entries WHERE source_memory_id=?)",
                (key,),
            )
        return result

    monkeypatch.setattr(graph, "index_memory", missing_links)
    with pytest.raises(ValueError):
        await api.merge(*args)
    assert await lab.indexes(engine) == before
    assert not await staging._stages(engine)


@pytest.mark.parametrize("change", ["persona", "uuid", "shared"])
async def test_undo_does_not_delete_a_reassigned_graph_vector(case, change):
    _, engine, api, args = case
    result = await api.merge(*args)
    key = result["ids"][0]
    store = engine.graph_vector_db.document_storage
    (doc,) = await store.get_documents(metadata_filters={"source_memory_id": key})
    gid = doc["id"]
    if change == "shared":
        async with engine._write_transaction() as db:
            await db.execute(
                "UPDATE graph_entries SET vector_doc_id=? WHERE source_memory_id=?",
                (gid, args[0][0]),
            )
    elif change == "persona":
        await engine.graph_memory_manager.graph_vector_retriever.update_metadata(
            gid, {"persona_id": "other"}
        )
    else:
        from sqlalchemy import text

        async with store.get_session() as sql, sql.begin():
            await sql.execute(
                text("UPDATE documents SET doc_id='replacement' WHERE id=:gid"),
                {"gid": gid},
            )
    before = await lab.indexes(engine)
    pending = await api.undo(result["batch"])
    assert pending["undone"] and pending.get("cleanup_pending")
    assert await lab.active(engine) == set(args[0])
    assert await lab.indexes(engine) == before
    assert await api.undo(result["batch"]) == pending
    assert await lab.indexes(engine) == before


async def test_missing_source_vector_stops_before_reserving_or_inserting(
    case, monkeypatch
):
    _, engine, api, args = case
    await engine.faiss_db.embedding_storage.delete([args[0][0]])

    async def unexpected(*a, **kw):
        pytest.fail("staging without a complete source index")

    monkeypatch.setattr(engine, "add_memory", unexpected)
    with pytest.raises(ValueError, match="Missing event vector"):
        await api.merge(*args)
    assert await api.recover() == {"status": "clean", "cleared": 0}


async def test_legacy_receipt_replay_and_undo_do_not_require_new_fields(case):
    _, engine, api, args = case
    before = await lab.indexes(engine)
    result = await api.merge(*args)
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE livingmemory_event_merges SET manifest=json_remove(manifest, '$.graph_documents') "
            "WHERE batch=?",
            (result["batch"],),
        )
    assert await api.merge(*args) == result
    assert await api.undo(result["batch"]) == {**result, "undone": True}
    assert await lab.indexes(engine) == before
