"""Conversation mutation fences and cancellation on the isolated LM host."""

import asyncio
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
from threading import Event
import time

import pytest

from astrbot_plugin_livingmemory.core import dreaming
from astrbot_plugin_livingmemory.storage.conversation_store import ConversationStore
from tests import test_dream_once as once
from tests import test_dream_window as w
from tests import test_native_events as native
from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
session = lab.session
service = lab.service
local_manager = native.local_manager
pytestmark = pytest.mark.asyncio


async def test_legacy_sessions_get_one_conservative_ingestion_clock(tmp_path):
    store = ConversationStore(str(tmp_path / "legacy.db"))
    await store.initialize()
    try:
        old = datetime(2001, 1, 1, tzinfo=timezone.utc)
        await w.activity(store, old)
    finally:
        await store.close()
    # Recreate the pre-upgrade schema in this disposable database.
    with closing(sqlite3.connect(store.db_path)) as db:
        for name in ("insert", "delete", "update", "move"):
            db.execute(f"DROP TRIGGER message_activity_{name}")
        db.execute("DROP TABLE message_activity")
    start = time.time()
    await store.initialize()
    try:
        initial = await store.activity_times(lab.ORIGIN)
        assert initial.clocks[:2] == (old.timestamp(), old.timestamp())
        assert start - 0.01 <= initial.clocks[2] <= time.time() + 0.01
        await w.activity(store, old)
        assert (await store.activity_times(lab.ORIGIN)).generation == 2
    finally:
        await store.close()


async def test_same_time_mutations_survive_reopening_and_follow_both_sessions(tmp_path):
    store = ConversationStore(str(tmp_path / "conversations.db"))
    await store.initialize()
    origin, other = lab.ORIGIN, lab.OTHER
    try:
        await w.activity(store, w.THREE)
        await w.activity(store, w.THREE, other)
        before = await store.activity_times(origin)
        await w.activity(store, w.THREE)
        duplicate = await store.activity_times(origin)
        assert duplicate.clocks[:2] == before.clocks[:2]
        assert duplicate.generation == before.generation + 1
        await store.update_message_metadata(1, {"synthetic": True})
        updated = await store.activity_times(origin)
        assert updated.generation == duplicate.generation + 1
        assert (await store.activity_times(other)).generation == 1
        with closing(sqlite3.connect(store.db_path)) as db:
            db.execute("UPDATE messages SET session_id=? WHERE id=1", (other,))
            db.commit()
            moved = await store.activity_times(origin)
            assert moved.generation == updated.generation + 1
            assert (await store.activity_times(other)).generation == 2
            db.execute("DELETE FROM messages WHERE id=1")
            db.rollback()
            assert (await store.activity_times(other)).generation == 2
            db.execute("DELETE FROM messages WHERE id=1")
            db.commit()
            assert (await store.activity_times(other)).generation == 3
    finally:
        await store.close()
    await store.initialize()
    try:
        assert await store.activity_times(origin) == moved
        assert (await store.activity_times(other)).generation == 3
    finally:
        await store.close()


async def test_delayed_delivery_uses_ingestion_clock_not_generation(
    session, local_manager
):
    plugin = session[0]
    store = plugin.initializer.conversation_manager.store
    await w.seed(plugin, 11)
    now = datetime.now(timezone.utc) + timedelta(minutes=1)
    night = now.astimezone(timezone(timedelta(hours=(3 - now.hour + 12) % 24 - 12)))
    await w.activity(store, night - once.DAY)
    assert await local_manager.dream_preview(now=night) == {"status": "busy"}
    current = await store.activity_times(lab.ORIGIN)
    assert current.clocks[0] == current.clocks[1] == (night - once.DAY).timestamp()
    assert 0 <= night.timestamp() - current.clocks[2] < 120
    with closing(sqlite3.connect(store.db_path)) as db:
        db.execute("UPDATE message_activity SET generation=9000000000")
        db.commit()
    ready = await local_manager.dream_preview(now=night + w.QUIET, startup=True)
    assert ready["status"] == "ready"


@pytest.mark.parametrize("phase", ["planner", "staging"])
async def test_same_clock_write_rejects_late_merge(
    session, local_manager, monkeypatch, phase
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    store = plugin.initializer.conversation_manager.store
    ids = await once.start(plugin)
    # Freeze ingestion time too. The generation must be sufficient by itself.
    with closing(sqlite3.connect(store.db_path)) as db:
        db.execute(
            "UPDATE message_activity SET landed_at=?",
            ((w.THREE - w.QUIET).timestamp(),),
        )
        db.commit()
    initial = await store.activity_times(lab.ORIGIN)
    add = engine.add_memory

    async def staging(*args, **kwargs):
        key = await add(*args, **kwargs)
        await w.activity(store, w.THREE - w.QUIET)
        return key

    class Edit(once.Local):
        async def __call__(self, prompt):
            if phase == "planner":
                await store.update_message_metadata(1, {"edited": True})
            return once.LINK

    if phase == "staging":
        monkeypatch.setattr(engine, "add_memory", staging)
    assert (await once.once(local_manager, Edit()))["status"] == "changed"
    final = await store.activity_times(lab.ORIGIN)
    assert final.clocks == initial.clocks and final.generation > initial.generation
    assert await native.active(engine) == set(ids)
    assert (await once.once(local_manager, once.Local(), 1))["status"] == "kept"


async def test_final_switch_excludes_another_sqlite_writer(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    store = plugin.initializer.conversation_manager.store
    await once.start(plugin)
    original = dreaming.finish

    def check_lock(*args):
        original(*args)
        with closing(sqlite3.connect(store.db_path, timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("UPDATE messages SET content='racing edit'")

    monkeypatch.setattr(dreaming, "finish", check_lock)
    result = await once.once(local_manager, once.Local(once.LINK))
    assert result["status"] == "merged"
    await w.activity(store, w.THREE)
    assert (await store.activity_times(lab.ORIGIN)).generation == 2


async def test_repeated_cancellation_holds_fence_through_worker_rollback(
    session, local_manager, monkeypatch
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    store = plugin.initializer.conversation_manager.store
    ids = await once.start(plugin)
    original = dreaming.finish
    entered, resume = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def pause(*args):
        original(*args)
        loop.call_soon_threadsafe(entered.set)
        assert resume.wait(5)

    monkeypatch.setattr(dreaming, "finish", pause)
    job = asyncio.create_task(once.once(local_manager, once.Local(once.LINK)))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        job.cancel()
        await asyncio.sleep(0)
        job.cancel()
        done, _ = await asyncio.wait({job}, timeout=0.05)
        assert not done
        with closing(sqlite3.connect(store.db_path, timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("UPDATE messages SET content='racing edit'")
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(job, 5)
    assert await native.active(engine) == set(ids)
    assert (await once.once(local_manager, once.Local(), 1))["status"] == "kept"


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
async def test_provider_suppressing_cancel_holds_scope_until_exit(
    session, local_manager, monkeypatch, stop
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    host = plugin.initializer.consolidation_manager
    ids = await once.start(plugin)
    entered, cancelled, resume, finished = (asyncio.Event() for _ in range(4))

    class Stubborn(once.Local):
        async def __call__(self, prompt):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                await resume.wait()
                finished.set()
                return once.LINK

    async def expire(tasks, *, timeout):
        assert timeout == 60
        await entered.wait()
        return set(), tasks

    try:
        if stop == "timeout":
            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "wait", expire)
                assert await once.once(local_manager, Stubborn()) == {
                    "status": "timeout"
                }
        else:
            job = asyncio.create_task(once.once(local_manager, Stubborn()))
            await asyncio.wait_for(entered.wait(), 5)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(job, 5)
        await asyncio.wait_for(cancelled.wait(), 5)
        await local_manager.close()
        async with host.offline_events(
            **native.SCOPE, local_embedding=engine.faiss_db.embedding_provider
        ) as reopened:
            next_planner = once.Local()
            assert (await once.once(reopened, next_planner))["status"] == "attempted"
            assert (await once.once(reopened, next_planner, 1))["status"] == "inflight"
            assert not next_planner.calls
            resume.set()
            await asyncio.wait_for(finished.wait(), 5)
            assert (await once.once(reopened, next_planner, 1))["status"] == "kept"
            assert len(next_planner.calls) == 1
            assert await native.active(engine) == set(ids)
    finally:
        resume.set()


async def test_close_waits_for_conversation_fence(tmp_path):
    """Teardown must not release the database reservation under an LM commit."""
    store = ConversationStore(str(tmp_path / "teardown.db"))
    await store.initialize()
    await w.activity(store, w.THREE)
    async with store.hold_activity(lab.ORIGIN):
        shutdown = asyncio.create_task(store.close())
        done, _ = await asyncio.wait({shutdown}, timeout=0.05)
        assert not done
        with closing(sqlite3.connect(store.db_path, timeout=0)) as writer:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                writer.execute("UPDATE messages SET content='racing edit'")
    await asyncio.wait_for(shutdown, 5)
    assert store.connection is None
