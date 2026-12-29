"""A retired event must not take a vector slot or change either FTS corpus."""

import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest

from astrbot_plugin_livingmemory.core.memory_scope import adapter_access
from astrbot_plugin_livingmemory.storage import organize_replacement
from tests import test_organize_replacement as replacement
from tests.test_plugin_blackbox import CONFIG
from tests.test_plugin_recall import ORIGIN, OTHER

service = replacement.service
session = replacement.session


@pytest.fixture(autouse=True)
def graph_enabled(monkeypatch, request):
    monkeypatch.setitem(
        CONFIG, "graph_memory", {"enabled": getattr(request, "param", True)}
    )


def _corpora(engine):
    with closing(sqlite3.connect(engine.db_path)) as db:
        docs = sorted(
            db.execute("SELECT doc_id, content FROM livingmemory_memories_fts")
        )
        entries = sorted(
            db.execute(
                "SELECT ge.source_memory_id, f.content FROM livingmemory_graph_entries_fts f "
                "JOIN graph_entries ge ON f.entry_id=ge.id"
            )
        )
        return docs, entries


async def _publish(session):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    a, b, request = await replacement.pair(session)
    before = _corpora(engine)
    assert all({key for key, _ in rows} == {a, b} for rows in before)
    batch = await api.publish(*request, **opts)
    rev = (await api.pending(**opts))["revision"]
    after = _corpora(engine)
    assert all(len(rows) > len(old) for rows, old in zip(after, before))
    return engine, (a, b), before, after, lambda: api.undo(rev, batch, **opts)


@pytest.mark.asyncio
async def test_undo_rolls_back_both_corpora_then_restores_them(session, monkeypatch):
    engine, _, before, after, undo = await _publish(session)
    original = organize_replacement.restore

    def fail_after_cleanup(*args):
        original(*args)
        raise sqlite3.IntegrityError("receipt failed")

    with monkeypatch.context() as patch:
        patch.setattr(organize_replacement, "restore", fail_after_cleanup)
        with pytest.raises(sqlite3.IntegrityError, match="receipt failed"):
            await undo()
    assert _corpora(engine) == after
    await undo()
    assert _corpora(engine) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["archive", "delete", "hide"])
async def test_source_loss_retires_only_affected_indexes_after_fts_swap(session, how):
    plugin, _, add, _, _ = session
    engine, (a, b), before, _, _ = await _publish(session)
    result = await plugin.initializer.index_validator.rebuild_indexes(engine)
    assert result["success"] and result["bm25_processed"] == 3 and not result["errors"]
    if how == "archive":
        assert await engine.archive_memories([a]) == 1
    elif how == "delete":
        assert await engine.delete_memory(a)
    else:
        async with engine._write_transaction() as db:
            await db.execute(
                "UPDATE documents SET metadata=json_set(metadata,'$.visibility','private') WHERE id=?",
                (a,),
            )
    expected = {b} if how != "hide" else {a, b}
    for rows, old in zip(_corpora(engine), before):
        assert rows == [row for row in old if row[0] in expected]
    assert await add("tea next。")


@pytest.mark.asyncio
async def test_shadow_indexes_cannot_resurrect_an_event_retired_mid_build(
    session, monkeypatch
):
    plugin, _, add, _, _ = session
    engine, _, before, _, undo = await _publish(session)
    validator = plugin.initializer.index_validator
    live = engine.bm25_retriever.fts_table
    shadow = await validator._create_bm25_shadow(live)
    async with engine._write_transaction() as db:
        await db.execute(f"INSERT INTO {shadow} SELECT * FROM {live}")
    replace = engine.graph_store.replace_all_from

    async def retire_then_switch(path):
        await undo()
        await validator._switch_bm25_shadow(live, shadow)
        await replace(path)

    monkeypatch.setattr(engine.graph_store, "replace_all_from", retire_then_switch)
    await engine.rebuild_graph_index()
    assert _corpora(engine) == before
    assert await add("tea next。")


@pytest.mark.asyncio
async def test_legacy_retired_corpora_cleaned_on_init_and_graph_upgrade(session):
    engine, _, before, _, undo = await _publish(session)
    with closing(sqlite3.connect(engine.db_path)) as db:
        db.execute(
            "CREATE TEMP TABLE old_fts AS SELECT * FROM livingmemory_memories_fts"
        )
        await undo()
        with db:
            db.execute("DELETE FROM livingmemory_memories_fts")
            db.execute("INSERT INTO livingmemory_memories_fts SELECT * FROM old_fts")
            db.execute("PRAGMA user_version = 0")
    await engine.bm25_retriever.initialize()
    await engine.graph_store.initialize()
    assert _corpora(engine) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("graph_enabled", [False], indirect=True)
async def test_undo_without_graph_tables(session):
    plugin, api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    assert engine.graph_store is None
    a, b, request = await replacement.pair(session)
    async with engine._write_transaction() as db:
        await db.execute("DROP TABLE IF EXISTS livingmemory_graph_entries_fts")
    batch = await api.publish(*request, **opts)
    await api.undo((await api.pending(**opts))["revision"], batch, **opts)
    rows = await engine.db_connection.execute_fetchall(
        "SELECT doc_id FROM livingmemory_memories_fts"
    )
    assert sorted(row[0] for row in rows) == [a, b]


@pytest.mark.asyncio
async def test_failed_delete_does_not_restore_retired_text_or_drop_active_text(
    session, monkeypatch
):
    engine, (a, b), before, after, undo = await _publish(session)
    event = next(key for key, _ in after[0] if key not in (a, b))
    monkeypatch.setattr(
        engine.vector_retriever, "delete_document", AsyncMock(return_value=False)
    )
    assert not await engine.delete_memory(event)
    assert _corpora(engine) == after
    await undo()
    assert not await engine.delete_memory(a)
    assert _corpora(engine) == before
    assert not await engine.delete_memory(event)
    assert _corpora(engine) == before


@pytest.mark.asyncio
async def test_graph_vectors_refill_past_stale_bindings_without_reembedding(
    session, monkeypatch
):
    engine, (a, b), _, _, undo = await _publish(session)
    graph = engine.graph_vector_retriever
    assert {hit.doc_id for hit in await graph.search("tea")} == {
        key for key, _ in _corpora(engine)[0] if key not in (a, b)
    }
    await undo()
    # Orphan vectors from another generation rank first, including duplicates
    # of a live parent. Filtering must precede both dedup and the final cut.
    query = "stale generation"
    for source in (a, a, b, b, 99999):
        await graph.add_entry(query, {"source_memory_id": source})
    provider = graph.faiss_db.embedding_provider
    embed = AsyncMock(wraps=provider.get_embedding)
    monkeypatch.setattr(provider, "get_embedding", embed)
    hits = await graph.search(query, k=2)
    embed.assert_awaited_once()
    assert {hit.doc_id for hit in hits} == {a, b}
    assert all(hit.content != query for hit in hits)
    assert {hit.doc_id for hit in await graph.search("tea")} == {a, b}


@pytest.mark.asyncio
async def test_undo_preserves_live_keyword_neighbor_but_not_shared_node_display(
    session,
):
    plugin, api, add, _, opts = session
    engine = plugin.initializer.memory_engine
    graph = engine.graph_keyword_retriever
    store = engine.graph_store
    a = await add("tea jasmine。tea spare mug。")
    b = await add("tea oolong。")
    c = await add("Tea spare mug!", topics=["cobalt"])
    d = await add("needle unrelated.", topics=["cobalt"])
    await add("foreign neighbor.", OTHER, topics=["cobalt"])

    async def matches():
        hits = await graph.search(
            "spare", limit=30, session_id=ORIGIN, persona_id="tea"
        )
        assert "retired-marker" not in repr(hits)
        return {hit.doc_id: hit.metadata["graph_match_source"] for hit in hits}

    before = await matches()
    assert c in before and "graph_edge_neighbor" in before[d]
    nodes = await store.search_nodes_by_tokens(["spare"])
    shared = next(n["id"] for n in nodes if n["canonical_value"] == "tea spare mug")
    groups = [[None, [[a, 0], [b, 0]]], ["standalone", [[a, 1]]]]
    batch = await api.publish(
        (await api.pending(**opts))["revision"], "mugs", groups, **opts
    )
    await api.undo((await api.pending(**opts))["revision"], batch, **opts)
    # A shared node may carry the last writer's label and metadata.
    async with engine._write_transaction() as db:
        await db.execute(
            """UPDATE graph_nodes SET node_value='retired-marker',
               metadata='{"label":"retired-marker"}' WHERE id=?""",
            (shared,),
        )
    assert shared not in {
        n["id"] for n in await store.search_nodes_by_tokens(["spare"])
    }
    assert await matches() == before
    assert shared in await store.search_node_ids_by_tokens(["spare"], 30)
    assert not await graph.search("spare", limit=30, session_id=OTHER, persona_id="tea")
    assert shared not in await store.search_node_ids_by_tokens(
        ["spare"], 30, session_id=OTHER
    )
    assert shared not in await store.search_node_ids_by_tokens(
        ["spare"], 30, persona_id="coffee"
    )
    with adapter_access(plugin.config_manager, "other", write=True):
        assert shared not in await store.search_node_ids_by_tokens(["spare"], 30)
    with adapter_access(plugin.config_manager, "host", write=True):
        assert shared in await store.search_node_ids_by_tokens(["spare"], 30)
        # An authorized retired link is not a witness for another adapter's live parent.
        async with engine._write_transaction() as db:
            await db.execute(
                "UPDATE documents SET metadata=json_set(metadata,'$.adapter_id','other') WHERE id=?",
                (c,),
            )
        assert shared not in await store.search_node_ids_by_tokens(["spare"], 30)
    # An ordinarily archived link still blocks the whole shared node, even
    # with both a live source and a retired organization output remaining.
    await add("Tea spare mug?", topics=["cobalt"])
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE documents SET metadata=json_set(metadata,'$.status','archived') WHERE id=?",
            (c,),
        )
    assert shared not in await store.search_node_ids_by_tokens(["spare"], 30)
    assert d not in await matches()


@pytest.mark.asyncio
async def test_no_expansion_from_retired_only_node_or_retired_edge(session):
    plugin, _, add, _, _ = session
    engine = plugin.initializer.memory_engine
    store = engine.graph_store
    # A legacy graph snapshot may contain an edge owned by an inactive
    # parent. It cannot justify expansion, even after a live fact is added.
    retired = await add("spare.", topics=["retired-marker"])
    neighbor = await add("needle.", topics=["retired-marker"])
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE documents SET metadata=json_set(metadata,'$.status','organize_retired') WHERE id=?",
            (retired,),
        )
    assert not await store.search_node_ids_by_tokens(["spare"], 30)
    live = await add("Spare!")
    hits = await engine.graph_keyword_retriever.search(
        "spare", limit=30, session_id=ORIGIN, persona_id="tea"
    )
    assert live in {hit.doc_id for hit in hits}
    assert neighbor not in {hit.doc_id for hit in hits}
    assert "retired-marker" not in repr(hits)


@pytest.mark.asyncio
async def test_graph_vector_binding_plan_starts_from_candidate_window(
    session, monkeypatch
):
    plugin, _, add, _, _ = session
    store = plugin.initializer.memory_engine.graph_store
    parent = await add("bound source.")
    vector = (await store.list_vector_doc_ids_by_source())[parent][0]
    plan = []
    async with store._reader.connect() as db:
        execute = db.execute_fetchall

        async def explain(sql, params=None):
            if "FROM json_each" in sql:
                plan.extend(
                    row[3] for row in await execute("EXPLAIN QUERY PLAN " + sql, params)
                )
            return await execute(sql, params)

        monkeypatch.setattr(db, "execute_fetchall", explain)
    assert await store.active_vector_pairs(
        {(parent, vector), (parent, vector + 1)}
    ) == {(parent, vector)}
    assert plan and "SCAN candidate" in plan[0], plan
