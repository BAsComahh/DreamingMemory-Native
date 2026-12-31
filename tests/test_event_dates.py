"""Native consolidation and chat injection on synthetic, scoped facts."""

import pytest

from astrbot_plugin_livingmemory.core.utils.formatting import (
    format_memories_for_injection,
)
from tests import test_native_events as native
from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
service = lab.service
session = lab.session
local_manager = native.local_manager
pytestmark = pytest.mark.asyncio


async def merge(manager, *parents):
    page = await manager.preview(list(parents))
    refs = [[doc["id"], i] for doc in page["items"] for i in range(len(doc["parts"]))]
    return await manager.merge(
        list(parents), page["revision"], "source-days", [[None, refs[::-1]]]
    )


async def only_hit(engine):
    (hit,) = await engine.search_memories(
        "tea rehearsal", k=1, session_id=lab.ORIGIN, persona_id="tea"
    )
    return hit


async def test_correction_tracks_live_sources_and_undo(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    plugin.config_manager.recall_engine["top_k"] = 1
    first = "Lee 说今天  九点排练。"
    second = "Lee 说后来改期了。"
    a = await lab.insert(plugin, first, time_tags=["2026-12-02"])
    b = await lab.insert(plugin, second, time_tags=["2026-12-05"])
    await lab.insert(
        plugin, "Lee 的另一场排练。", origin=lab.OTHER, time_tags=["2026-12-08"]
    )
    before = await native.facts(engine)
    batch = await merge(local_manager, a, b)
    hit = await only_hit(engine)
    assert hit.metadata["retrieved_atom_ids"] == [before[0][0], before[1][0]]
    assert hit.metadata["fact_sources"] == [
        {"atom_id": before[0][0], "source_id": a, "date": "2026-12-02"},
        {"atom_id": before[1][0], "source_id": b, "date": "2026-12-05"},
    ]
    text = await lab.injected(plugin)
    body = " ".join((first.replace("  ", " "), second))
    n = len(body) - len(second) - 1
    assert text.count("记忆 #") == 1
    label = f"第1条(1–{n})=2026-12-02，第2条({n + 2}–{len(body)})=2026-12-05"
    assert label in text
    assert text.count(body) == 1 and "另一场" not in text and "2026-12-08" not in text
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=1 WHERE id=?", (before[0][0],)
        )
    current = await lab.injected(plugin)
    assert f"第1条(1–{len(second)})=2026-12-05" in current
    assert "2026-12-02" not in current and "九点" not in current
    assert second in current and "第2条" not in current
    await local_manager.undo(batch["batch"])
    restored = await lab.injected(plugin)
    assert "九点" not in restored and "第1条(" not in restored


async def test_ambiguous_sources_never_borrow_a_day(session, local_manager):
    plugin = session[0]
    labels = [[], ["2026-12-02", "2026-12-03"], ["2026-02-30"], ["明天"]]
    parts = ["今天排练。", "后来取消。", "另行通知。", "下周待定。"]
    parents = [
        await lab.insert(plugin, part, time_tags=tags)
        for part, tags in zip(parts, labels, strict=True)
    ]
    await merge(local_manager, *parents)
    text = await lab.injected(plugin)
    block = next(s for s in text.split("\n\n") if s.startswith("记忆 #"))
    assert block.splitlines()[-1] == " ".join(parts)
    assert block.count("=不详") == len(parts)
    assert "2026-" not in block and "明天" not in block
    assert " · " not in block.partition("重要性 ")[2].splitlines()[0]


async def test_one_source_range_and_an_undated_correction(session, local_manager):
    plugin = session[0]
    a = await lab.insert(plugin, "今天开会。", "在西厅。", time_tags=["2026-12-20"])
    b = await lab.insert(plugin, "改到东厅。")
    await merge(local_manager, a, b)
    text = await lab.injected(plugin)
    assert "第1–2条(1–10)=2026-12-20，第3条(12–16)=不详" in text
    assert text.count("2026-12-20") == 1 and "今天开会。 在西厅。 改到东厅。" in text
    hit = await only_hit(plugin.initializer.memory_engine)
    # A mismatched view must not reuse a partially aligned date or the union.
    hit.metadata["fact_sources"].reverse()
    assert "Source time:" not in format_memories_for_injection([hit])


@pytest.mark.parametrize("size", [399, 400])
async def test_long_body_stays_whole_and_leaves_next_slot(session, local_manager, size):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    end = "已取消。"
    old = "甲" * (size - len(end) - 1)
    a = await lab.insert(plugin, old, time_tags=["2026-12-02"])
    b = await lab.insert(plugin, end, time_tags=["2026-12-05"])
    await merge(local_manager, a, b)
    hit = await only_hit(engine)
    body = f"{old} {end}"
    single = format_memories_for_injection([hit])
    assert body in single and "来源日" in single
    assert not format_memories_for_injection([hit], max_chars=len(single) - 1)
    both = format_memories_for_injection([hit, {"content": "独立事项。"}])
    assert len(both) <= 3000 and body in both and "独立事项。" in both


async def test_projected_facts_use_per_source_dates_and_no_merge_timestamp(session):
    plugin, api, _, _, opts = session
    plugin.config_manager.recall_engine["top_k"] = 1
    first = "Lee 说今天彩排。"
    second = "后来取消了。"
    a = await lab.insert(plugin, first, time_tags=["2026-12-02", "2026-12-04"])
    b = await lab.insert(plugin, second, time_tags=["2026-12-05"])
    page = await api.pending(**opts)
    await api.publish(page["revision"], "dates", [[None, [[b, 0], [a, 0]]]], **opts)
    text = await lab.injected(plugin)
    block = next(s for s in text.split("\n\n") if s.startswith("记忆 #"))
    assert "2026-12-02" not in block and "2026-12-04" not in block
    assert "不详、2026-12-05" in block
    assert block.splitlines()[-1] == first + " " + second
    assert " · " not in block.partition("重要性 ")[2].splitlines()[0]
