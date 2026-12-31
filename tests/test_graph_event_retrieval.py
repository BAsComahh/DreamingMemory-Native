"""Native event graph retrieval, with real FAISS and a synthetic local encoder."""

import pytest

from tests import test_native_events as events

lab = events.lab
graph_enabled = events.graph_enabled
service = events.service
session = events.session
local_manager = events.local_manager
pytestmark = pytest.mark.asyncio


async def test_archived_graph_neighbors_cannot_fill_the_candidate_window(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    provider = engine.graph_vector_db.embedding_provider
    query = "synthetic graph query"
    calls = []

    async def embed(text):
        # The five old graph vectors are strictly closer than the merged one.
        # k=1 starts with a window of four in a scoped native FAISS search.
        calls.append(text)
        head = [1.0, 0.0] if text == query or "Atom:" in text else [0.8, 0.6]
        return head + [0.0] * (provider.get_dim() - 2)

    monkeypatch.setattr(provider, "get_embedding", embed)
    facts = [f"tea rehearsal update {i}" for i in range(5)]
    ids = [await lab.insert(plugin, fact) for fact in facts]

    async def top():
        calls.clear()
        results = await engine.graph_vector_retriever.search(
            query, 1, lab.ORIGIN, "tea"
        )
        assert calls == [query]
        return [r.doc_id for r in results]

    before = await top()
    assert len(before) == 1 and before[0] in ids
    page = await local_manager.preview(ids)
    receipt = await local_manager.merge(
        ids, page["revision"], "neighbors", [[None, [[key, 0] for key in ids]]]
    )
    assert await top() == receipt["ids"]
    plugin.config_manager.recall_engine["top_k"] = 1
    injected = await lab.injected(plugin)
    assert injected.count("记忆 #") == 1
    assert all(injected.count(fact) == 1 for fact in facts)
    assert (await local_manager.undo(receipt["batch"]))["undone"]
    assert await top() == before


async def test_graph_embedding_preserves_final_fact_beyond_node_limit(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    facts = [f"第{i}次排练完成。" for i in range(9)] + ["最终改到七号码头。"]
    facts[0] += " \t " * 1500 + "地点待定。"
    first = await lab.insert(plugin, *facts[:-1])
    last = await lab.insert(plugin, facts[-1])
    page = await local_manager.preview([first, last])
    parts = [part for item in page["items"] for part in item["parts"]]
    assert len(parts) == len(facts) > engine.graph_extractor.max_facts
    body = " ".join(" ".join(parts).split())
    provider = engine.graph_vector_db.embedding_provider
    encode = provider.get_embedding
    prefix = "passage: "
    inputs = []
    # The synthetic encoder reads UTF-8 bytes. Give it one byte too few for
    # the graph prefix, then exactly enough. This is not a BGE token estimate.
    budget = len((prefix + body).encode()) - 1

    async def capture(text):
        inputs.append(text)
        if len(text.encode()) > budget:
            raise ValueError("synthetic encoder input too long")
        return await encode(text)

    monkeypatch.setattr(provider, "get_embedding", capture)
    graph = engine.graph_vector_retriever
    monkeypatch.setattr(
        graph, "config", {**graph.config, "embedding_doc_prefix": prefix}
    )
    refs = [[first, j] for j in range(len(facts) - 1)] + [[last, 0]]
    args = ([first, last], page["revision"], "tail", [[None, refs]])
    with pytest.raises(ValueError, match="synthetic encoder input too long"):
        await local_manager.merge(*args)
    assert inputs[-1] == prefix + body
    assert await events.active(engine) == {first, last}

    budget += 1
    receipt = await local_manager.merge(*args)
    assert inputs[-1] == prefix + body
    assert inputs[-1].count(facts[-1]) == 1
    assert inputs[-1].endswith(facts[-1])
    assert (await local_manager.undo(receipt["batch"]))["undone"]
