"""The offline planner and native publication must be able to share one page."""

import json
import time

import pytest

from astrbot_plugin_livingmemory.core import dreaming, native_events, organize_atoms
from tests import test_dream_once as once
from tests import test_native_events as native
from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
session = lab.session
service = lab.service
local_manager = native.local_manager


class Recorder(once.Local):
    async def __call__(self, raw):
        self.encoded = len(raw.encode())
        return await super().__call__(raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("long_tails", [False, True])
async def test_long_incompatible_run_cannot_evict_only_short_partner(
    session, local_manager, long_tails
):
    plugin = session[0]
    await once.w.activity(
        plugin.initializer.conversation_manager.store, once.w.THREE - once.w.QUIET
    )

    def extra(prefix, n):
        return [prefix * 398 + f"{j:02}" for j in range(n)] if long_tails else []

    if long_tails:
        await lab.insert(plugin, "s" * 101, *extra("S", 14))
    first = ["a" * 110, *extra("A", 6)]
    last = ["c" * 250, *extra("C", 6)]
    await lab.insert(plugin, *first)
    for n in range(20):
        await lab.insert(plugin, f"{n:02}" + "b" * 298)
    await lab.insert(plugin, *last)
    planner = Recorder()
    assert (await once.once(local_manager, planner))["status"] == "kept"
    parts = [d["parts"] for d in planner.calls[0]]
    assert first in parts and last in parts and len(parts) <= 20


@pytest.mark.asyncio
async def test_exact_utf8_budget_and_no_attempt_without_a_pair(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    ids = await once.start(plugin)
    planner = Recorder()
    items = (await local_manager.preview(ids))["items"]
    # Include the instruction, punctuation, booleans, whitespace, JSON escapes
    # and multibyte time tags in the exact limit, not just normalized words.
    items[0]["time_tags"] = ['夜\n"\\' * 3000]
    items[1]["time_tags"] = [""]
    base = dreaming.prompt({"items": items[:2], "reviewed": []})
    pad = 32768 - len(base.encode())
    assert 0 < pad < 16384
    async with engine._write_transaction() as db:
        await db.executemany(
            "UPDATE documents SET metadata=json_set(metadata,'$.time_tags',json_array(?)) WHERE id=?",
            [(items[0]["time_tags"][0], ids[0]), (" " * (pad + 1), ids[1])],
        )
        await db.executemany(
            "UPDATE memory_atoms SET content=? WHERE parent_memory_id=?",
            [(f"left{i}" + " " * 32768 + "right", i) for i in ids[2:]],
        )
    assert (await once.once(local_manager, planner))["status"] == "few"
    assert not planner.calls
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE documents SET metadata=json_set(metadata,'$.time_tags',json_array(?)) WHERE id=?",
            (" " * pad, ids[1]),
        )
    assert (await once.once(local_manager, planner))["status"] == "kept"
    assert planner.encoded == 32768
    assert len(planner.calls[0]) == 2
    assert planner.calls[0][0]["time_tags"] == items[0]["time_tags"]
    seen = await engine.db_connection.execute_fetchall(
        "SELECT 1 FROM livingmemory_dream_seen"
    )
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_no_structurally_usable_pair_does_not_consume_day(session, local_manager):
    plugin = session[0]
    await once.start(plugin, 0)
    for i in range(21):
        await lab.insert(plugin, "paper" * 40 + str(i))
    planner = Recorder()
    assert (await once.once(local_manager, planner))["status"] == "few"
    assert not planner.calls
    await lab.insert(plugin, "short")
    assert (await once.once(local_manager, planner))["status"] == "kept"
    assert len(planner.calls[0]) == 20
    assert planner.calls[0][-1]["parts"] == ["short"]


@pytest.mark.asyncio
async def test_large_earliest_record_does_not_block_later_days(session, local_manager):
    plugin = session[0]
    await lab.insert(plugin, "first", time_tags=["界" * 20000])
    # Each of these fits beside one peer, never both. The last needs a bridge.
    for i in range(11):
        await lab.insert(plugin, f"event {i}", time_tags=["a" * 12000])
    await once.start(plugin, 0)
    planner = Recorder()
    for day in range(6):
        assert (await once.once(local_manager, planner, day))["status"] == "kept"
        assert len(planner.calls[-1]) == 2
        assert planner.encoded <= 32768
    assert [
        doc["parts"][0] for page in planner.calls for doc in page if not doc["reviewed"]
    ] == [f"event {i}" for i in range(11)]
    assert (await once.once(local_manager, planner, 6))["status"] == "few"
    assert len(planner.calls) == 6


@pytest.mark.asyncio
async def test_full_reference_page_and_257th_deferred(session, local_manager):
    plugin = session[0]
    for label in ("A", "B"):
        await lab.insert(plugin, *(f"{label}{i}" for i in range(128)))
    await once.start(plugin, 9)
    planner = Recorder()
    assert (await once.once(local_manager, planner))["status"] == "kept"
    assert [len(p["parts"]) for p in planner.calls[0]] == [128, 128]
    assert (await once.once(local_manager, planner, 1))["status"] == "kept"
    page = planner.calls[1]
    assert sum(len(p["parts"]) for p in page) <= 256
    assert len([p for p in page if not p["reviewed"]]) == 9
    assert (await once.once(local_manager, planner, 2))["status"] == "unchanged"
    selected = [{"id": n, **p} for n, p in enumerate(planner.calls[0], 1)]
    groups = dreaming.compile_groups({"items": selected, "reviewed": []}, once.LINK)
    assert sum(len(refs) for _, refs in groups) == 256
    selected.append({"id": 3, "parts": ["extra"]})
    with pytest.raises(ValueError, match="references"):
        dreaming.compile_groups({"items": selected, "reviewed": []}, once.LINK)


@pytest.mark.asyncio
async def test_impossible_decision_never_drops_remainders(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    for label in ("A", "B"):
        await lab.insert(plugin, label, *(label * 199 + str(i) for i in range(10)))
    await once.start(plugin, 9)
    before = await native.facts(engine)
    planner = Recorder(once.LINK)
    assert (await once.once(local_manager, planner))["status"] == "rejected"
    assert await native.facts(engine) == before
    planner.result = once.KEEP
    assert (await once.once(local_manager, planner, 1))["status"] == "kept"
    assert planner.calls[1] == planner.calls[0]


def test_contiguous_packing_stops_at_linked_gaps_and_400_chars():
    page = {
        "items": [
            {"id": 1, "parts": ["a" * 200, "b" * 199, "c", "d", "e"]},
            {"id": 2, "parts": [str(i) for i in range(18)]},
        ],
        "reviewed": [],
    }
    groups = dreaming.compile_groups(page, '{"groups":[["1.4","2.1"]]}')
    assert [refs for _, refs in groups] == [
        [[1, 3], [2, 0]],
        [[1, 0], [1, 1]],
        [[1, 2]],
        [[1, 4]],
        [[2, i] for i in range(1, 18)],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, outputs", [(9, 20), (10, 3)])
async def test_remainders_preserve_every_atom_and_undo(
    session, local_manager, extra, outputs
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    a = await lab.insert(plugin, lab.FIRST, *(f"parcel {i}" for i in range(10)))
    b = await lab.insert(plugin, lab.SECOND, *(f"book {i}" for i in range(extra)))
    rest = await once.start(plugin, 9)
    before = await native.facts(engine)
    result = await once.once(local_manager, once.Local(once.LINK))
    assert result["status"] == "merged"
    receipt = result["receipt"]
    assert len(receipt["ids"]) == outputs
    assert await native.active(engine) == {*rest, *receipt["ids"]}
    assert len(await native.facts(engine)) == len(before)
    if extra == 10:
        # Only same-source consecutive leftovers can share an output.
        for key, prefix in zip(receipt["ids"][1:], ("parcel", "book"), strict=True):
            rows = await engine.atom_store.get_by_parent(key)
            assert [f.content for f in rows] == [f"{prefix} {i}" for i in range(10)]
    assert (await local_manager.undo(receipt["batch"]))["undone"]
    assert await native.facts(engine) == before
    assert await native.active(engine) == {a, b, *rest}


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [False, True])
async def test_seen_scan_is_batched(session, capsys, installed):
    """Run a full scan in a rollback-only transaction over a synthetic SQL history."""
    engine = session[0].initializer.memory_engine
    origin, persona = lab.ORIGIN, "tea"
    scope = organize_atoms.atom_scope(origin, persona)

    def scan(db):
        keys = range(1, 2001)
        meta = dict(session_id=origin, persona_id=persona, atom_types=["fact"])
        db.executemany(
            "INSERT INTO documents(id,doc_id,text,metadata) VALUES(?,?,?,?)",
            [
                (i, str(i), "synthetic", json.dumps(dict(meta, create_time=i)))
                for i in keys
            ],
        )
        db.executemany(
            "INSERT INTO memory_atoms(parent_memory_id,content,session_id,persona_id,"
            "created_at,last_accessed_at,expires_at) VALUES(?,?,?,?,1,1,4102444800)",
            [(i, f"part {i}", origin, persona) for i in keys],
        )
        dreaming.claim(db, scope, "dream-1", "synthetic")
        parents = organize_atoms.parents(db, keys, origin, persona)
        assert len(parents) == len(keys)
        db.executemany(
            "INSERT INTO livingmemory_dream_seen VALUES(?,?)",
            [(scope, dreaming.review_key(p)) for p in parents.values()],
        )
        if installed:
            native_events.organize_store.install(db)
            # Both live links and a guard left by public undo must stay out,
            # even if the linked versions have never been seen by Dreaming.
            db.executemany(
                "INSERT INTO organize_atom_parents VALUES(?,?,?)",
                [("1", scope, 1), ("2", scope, None)],
            )
            db.executemany(
                "DELETE FROM livingmemory_dream_seen WHERE scope=? AND version=?",
                [(scope, dreaming.review_key(parents[k])) for k in (1, 2)],
            )
        statements = []
        db.set_trace_callback(statements.append)
        start = time.perf_counter()
        page, _ = native_events.dream_preview(
            db, origin, persona, "dream-2", automatic=True
        )
        took = time.perf_counter() - start
        db.set_trace_callback(None)
        db.rollback()
        assert page == {"status": "unchanged"}
        seen = sum("FROM livingmemory_dream_seen" in sql for sql in statements)
        with capsys.disabled():
            print(
                f"installed={installed}, history={len(keys)}, SQL={len(statements)}, seen={seen}, ms={took * 1000:.2f}"
            )
        assert seen <= 100
        assert len(statements) <= 310

    native_events.transaction(engine.db_path, scan, write=True)


@pytest.mark.asyncio
async def test_incompatible_recent_bridges_do_not_strand_a_correction(
    session, local_manager
):
    plugin = session[0]
    await once.start(plugin, 0)
    await lab.insert(plugin, "plan")
    for i in range(10):
        await lab.insert(plugin, "x" * 299 + str(i))
    planner = Recorder()
    assert (await once.once(local_manager, planner))["status"] == "kept"
    await lab.insert(plugin, "corrected" + "y" * 291)
    assert (await once.once(local_manager, planner, 1))["status"] == "kept"
    page = planner.calls[-1]
    assert 2 <= len(page) <= 3
    assert any(p["reviewed"] and p["parts"] == ["plan"] for p in page)
    assert not page[-1]["reviewed"]
    assert (await once.once(local_manager, planner, 2))["status"] == "unchanged"


def test_shortest_fact_is_not_always_the_cheapest_document():
    budget = dreaming.PageBudget()

    def add(key, text, size):
        budget.offer(
            key,
            organize_atoms.Parent(
                str(key),
                {"time_tags": ["x" * size]},
                [organize_atoms.Fact(key, text, str(key), 4102444800)],
            ),
        )

    add(1, "a", 25000)
    add(2, "bb", 13000)
    for key in range(3, 23):
        add(key, str(key) + "z" * 210, 22000)
    add(23, "c" * 300, 12000)
    assert set(budget.current) == {2, 23}
