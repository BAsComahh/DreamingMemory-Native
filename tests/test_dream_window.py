"""Synthetic private conversations on LM's initialized host and its two stores."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from astrbot_plugin_livingmemory.core.models.conversation_models import Message
from tests import test_native_events as native
from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
session = lab.session
service = lab.service
local_manager = native.local_manager
case = native.case
pytestmark = pytest.mark.asyncio
THREE = datetime(2030, 1, 9, 3, tzinfo=timezone(timedelta(hours=8)))
QUIET = timedelta(hours=3)


async def activity(store, when, origin=lab.ORIGIN):
    await store.add_message(
        Message(
            id=0,
            session_id=origin,
            role="user",
            content="synthetic activity",
            sender_id="alice",
            platform="host",
            timestamp=when.timestamp(),
        )
    )


async def seed(plugin, n, offset=0):
    return [await lab.insert(plugin, f"library ribbon {offset + i}") for i in range(n)]


async def test_time_and_incremental_threshold_use_stored_activity(
    session, local_manager
):
    plugin = session[0]
    store = plugin.initializer.conversation_manager.store
    preview = local_manager.dream_preview
    assert await preview(now=THREE) == {"status": "unknown"}
    with pytest.raises(ValueError):
        await preview(now=THREE.replace(tzinfo=None))
    with pytest.raises(ValueError):
        await preview(now=THREE, startup="yes")
    await activity(store, THREE - QUIET)
    await activity(store, THREE, lab.OTHER)
    assert await preview(now=THREE - timedelta(seconds=1), startup=True) == {
        "status": "outside"
    }
    ids = await seed(plugin, 10)
    await lab.insert(plugin, "other chat", origin=lab.OTHER)
    await lab.insert(plugin, "other persona", persona="coffee")
    assert await preview(now=THREE) == {"status": "few", "count": 10}
    ids += await seed(plugin, 1, 10)
    first = await preview(now=THREE)
    assert first["status"] == "ready"
    assert [item["id"] for item in first["items"]] == ids
    assert await preview(now=THREE) == first
    assert (await preview(now=THREE.replace(hour=4, minute=59, second=59))) == first
    assert await preview(now=THREE.replace(hour=5)) == {"status": "outside"}
    assert await preview(now=THREE.replace(hour=9), startup=True) == first
    await activity(store, THREE + timedelta(seconds=1))
    assert await preview(now=THREE) == {"status": "unknown"}
    assert await preview(now=THREE.replace(hour=6), startup=True) == {"status": "busy"}
    # An out-of-order message changes last_active_at but must not hide the later message.
    await activity(store, THREE - QUIET)
    assert await preview(now=THREE.replace(hour=6), startup=True) == {"status": "busy"}
    assert await preview(
        now=THREE.replace(hour=8), startup=True, expected=first["ticket"]
    ) == {"status": "changed"}


async def test_only_commits_consume_the_day_and_undo_does_not_requeue(
    session, local_manager
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    host = plugin.initializer.consolidation_manager
    await activity(plugin.initializer.conversation_manager.store, THREE - QUIET)
    ids = await seed(plugin, 24)
    before = await native.facts(engine)
    page = await local_manager.dream_preview(now=THREE)
    assert [item["id"] for item in page["items"]] == ids[:20]
    assert before == await native.facts(engine)
    assert await native.active(engine) == set(ids)
    assert page == await local_manager.dream_preview(now=THREE, expected=page["ticket"])
    # A reviewed plan references two sources. Leave all others untouched.
    groups = [[None, [[ids[0], 0], [ids[1], 0]]]]
    receipt = await local_manager.merge(
        ids[:20], page["revision"], page["request_id"], groups
    )
    assert await native.active(engine) == {*ids[2:], *receipt["ids"]}
    await local_manager.close()
    provider = engine.faiss_db.embedding_provider
    async with host.offline_events(**native.SCOPE, local_embedding=provider) as resumed:
        assert await resumed.dream_preview(now=THREE.replace(hour=9), startup=True) == {
            "status": "done"
        }
        tomorrow = THREE + timedelta(days=1)
        newer = await resumed.dream_preview(now=tomorrow)
        assert newer["request_id"] != page["request_id"]
        assert [i["id"] for i in newer["items"]] == ids[2:22]
        assert (await resumed.undo(receipt["batch"]))["undone"]
        assert await native.facts(engine) == before
        assert await resumed.dream_preview(now=THREE) == {"status": "done"}
        assert [
            i["id"] for i in (await resumed.dream_preview(now=tomorrow))["items"]
        ] == ids[2:22]


async def test_busy_transition_and_shutdown_withhold_preview(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    store = plugin.initializer.conversation_manager.store
    await activity(store, THREE - QUIET)
    await seed(plugin, 11)
    original = store.activity_times

    async def chat_during_preview(origin):
        times = await original(origin)
        await activity(store, THREE - timedelta(minutes=1))
        return times

    with monkeypatch.context() as patch:
        patch.setattr(store, "activity_times", chat_during_preview)
        assert await local_manager.dream_preview(now=THREE) == {"status": "changed"}
    entered, resume = asyncio.Event(), asyncio.Event()

    async def wait_for_close(origin):
        entered.set()
        await resume.wait()
        return await original(origin)

    monkeypatch.setattr(store, "activity_times", wait_for_close)
    job = asyncio.create_task(
        local_manager.dream_preview(now=THREE + timedelta(days=1))
    )
    await asyncio.wait_for(entered.wait(), 3)
    closing = asyncio.create_task(local_manager.close())
    await asyncio.sleep(0)
    resume.set()
    with pytest.raises(PermissionError):
        await asyncio.wait_for(job, 5)
    await asyncio.wait_for(closing, 5)


async def test_disqualified_prefix_and_grouped_records_do_not_fill_the_window(
    session, local_manager
):
    plugin, service_api, _, _, opts = session
    engine = plugin.initializer.memory_engine
    await activity(plugin.initializer.conversation_manager.store, THREE - QUIET)
    _, _, _, plan = await lab.pair(session)
    await service_api.publish(*plan, **opts)
    # More invalid records than an entire candidate page.
    blocked = await seed(plugin, 21, 100)
    async with engine._write_transaction() as db:
        await db.executemany(
            "UPDATE memory_atoms SET persona_id='wrong' WHERE parent_memory_id=?",
            [(key,) for key in blocked],
        )
    expired = await lab.insert(plugin, "retired")
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET expires_at=0 WHERE parent_memory_id=?", (expired,)
        )
    ids = await seed(plugin, 11)
    page = await local_manager.dream_preview(now=THREE)
    assert [i["id"] for i in page["items"]] == ids
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET status='forgotten' WHERE parent_memory_id=?",
            (ids[0],),
        )
    assert await local_manager.dream_preview(now=THREE) == {
        "status": "few",
        "count": 10,
    }


async def test_impossible_atom_is_not_counted_or_clipped(session, local_manager):
    plugin = session[0]
    await activity(plugin.initializer.conversation_manager.store, THREE - QUIET)
    # Even on its own this fact cannot fit into a complete native event.
    giant = "坡" * 401
    await lab.insert(plugin, giant, "short sibling")
    ids = await seed(plugin, 10)
    assert await local_manager.dream_preview(now=THREE) == {
        "status": "few",
        "count": 10,
    }
    # A long document with two separable, individually usable facts stays eligible.
    last = await lab.insert(plugin, "南" * 220, "北" * 220)
    ready = await local_manager.dream_preview(now=THREE)
    assert [i["id"] for i in ready["items"]] == [*ids, last]
    assert ready["items"][-1]["parts"] == ["南" * 220, "北" * 220]


async def test_fact_forgotten_during_last_clock_read_never_leaves_host(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    store = plugin.initializer.conversation_manager.store
    await activity(store, THREE - QUIET)
    ids = await seed(plugin, 12)
    original = store.activity_times
    checks = 0

    async def invalidate(origin):
        nonlocal checks
        checks += 1
        if checks == 2:
            async with engine._write_transaction() as db:
                await db.execute(
                    "UPDATE memory_atoms SET status='forgotten' WHERE parent_memory_id=?",
                    (ids[0],),
                )
        return await original(origin)

    monkeypatch.setattr(store, "activity_times", invalidate)
    assert await local_manager.dream_preview(now=THREE) == {"status": "changed"}
    fresh = await local_manager.dream_preview(now=THREE)
    assert [i["id"] for i in fresh["items"]] == ids[1:]


@pytest.mark.parametrize("fault", ["staging", "pending_cleanup"])
async def test_stop_on_incomplete_maintenance(case, monkeypatch, fault):
    plugin, engine, events, args = case
    await activity(plugin.initializer.conversation_manager.store, THREE - QUIET)
    await seed(plugin, 11)
    if fault == "staging":
        write = engine.add_memory

        async def interrupt(*a, **kw):
            await write(*a, **kw)
            raise asyncio.CancelledError

        monkeypatch.setattr(engine, "add_memory", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await events.merge(*args)
    else:
        res = await events.merge(*args)

        async def fail(*_):
            raise OSError("interrupted")

        monkeypatch.setattr(engine.graph_memory_manager, "batch_delete_memories", fail)
        assert (await events.undo(res["batch"]))["cleanup_pending"]
    assert await events.dream_preview(now=THREE) == {"status": "maintenance"}
