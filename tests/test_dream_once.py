"""One offline decision at most, against real LM storage."""

import asyncio
from datetime import timedelta
import json

import pytest

from astrbot_plugin_livingmemory.core.memory_scope import current_adapter_access
from tests import test_dream_window as w
from tests import test_native_events as native
from tests import test_organize_atoms as lab

graph_enabled = lab.graph_enabled
session = lab.session
service = lab.service
local_manager = native.local_manager
pytestmark = pytest.mark.asyncio
DAY = timedelta(days=1)
KEEP = '{"groups":[]}'
LINK = '{"groups":[["1.1","2.1"]]}'


class Local:
    livingmemory_offline = True

    def __init__(self, result=KEEP):
        self.calls = []
        self.result = result

    async def __call__(self, request):
        assert current_adapter_access.get() is None
        payload = json.loads(request)
        self.calls.append(payload["documents"])
        return self.result


async def start(plugin, count=11):
    await w.activity(plugin.initializer.conversation_manager.store, w.THREE - w.QUIET)
    return await w.seed(plugin, count)


async def once(api, planner, day=0):
    return await api.dream_once(planner, clock=lambda: w.THREE + day * DAY)


async def test_only_extending_ttl_does_not_pay_twice(session, local_manager):
    plugin = session[0]
    ids = await start(plugin)
    engine = plugin.initializer.memory_engine
    planner = Local()
    assert (await once(local_manager, planner))["status"] == "kept"
    before = await local_manager.preview(ids)
    atom = (await engine.atom_store.get_by_parent(ids[0]))[0]
    await engine.atom_store.reinforce(atom.atom_id)
    assert (await local_manager.preview(ids))["revision"] != before["revision"]
    assert (await once(local_manager, planner, 1))["status"] == "unchanged"
    assert len(planner.calls) == 1


async def test_revoked_offline_planner_drops_late_answer(session, local_manager):
    plugin = session[0]
    ids = await start(plugin)

    class Lost(Local):
        async def __call__(self, payload):
            self.livingmemory_offline = False
            return LINK

    assert (await once(local_manager, Lost()))["status"] == "changed"
    assert await native.active(plugin.initializer.memory_engine) == set(ids)
    assert (await once(local_manager, Local(), 1))["status"] == "kept"


async def test_skip_reviewed_prefix_and_do_not_send_same_input_daily(
    session, local_manager
):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    ids = await start(plugin, 21)
    await lab.insert(plugin, "elsewhere", origin=lab.OTHER)
    await lab.insert(plugin, "coffee_only", persona="coffee")
    before = await native.facts(engine)
    planner = Local()
    assert (await once(local_manager, planner))["status"] == "kept"
    assert len(planner.calls[0]) == 20
    assert (await once(local_manager, planner))["status"] == "done"
    assert (await once(local_manager, planner, 1))["status"] == "kept"
    assert 2 <= len(planner.calls[1]) <= 3
    assert planner.calls[1][-1]["parts"] == ["library ribbon 20"]
    assert (await once(local_manager, planner, 2))["status"] == "unchanged"
    assert len(planner.calls) == 2
    assert all(
        set(item) == {"parts", "time_tags", "reviewed"}
        for page in planner.calls
        for item in page
    )
    assert all(
        item["parts"][0].startswith("library ribbon")
        for page in planner.calls
        for item in page
    )
    assert before == await native.facts(engine)
    async with engine._write_transaction() as db:
        await db.execute(
            "UPDATE memory_atoms SET content='revised' WHERE parent_memory_id=?",
            (ids[3],),
        )
    assert (await once(local_manager, planner, 2))["status"] == "kept"
    assert any(
        d["parts"] == ["revised"] and not d["reviewed"] for d in planner.calls[-1]
    )


async def test_automatic_remainders_and_undo(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    a = await lab.insert(plugin, lab.FIRST, lab.SPARE, time_tags=["2026-12-02"])
    b = await lab.insert(plugin, lab.SECOND, time_tags=["2026-12-05"])
    others = await start(plugin, 11)
    before = await native.facts(engine)
    planner = Local(LINK)
    result = await once(local_manager, planner)
    assert result["status"] == "merged"
    assert [doc["time_tags"] for doc in planner.calls[0][:2]] == [
        ["2026-12-02"],
        ["2026-12-05"],
    ]
    receipt = result["receipt"]
    x, spare = receipt["ids"]
    assert await native.active(engine) == {*others, x, spare}
    assert [f.content for f in await engine.atom_store.get_by_parent(spare)] == [
        lab.SPARE
    ]
    assert (await once(local_manager, planner))["status"] == "done"
    assert (await local_manager.undo(receipt["batch"]))["undone"]
    assert before == await native.facts(engine)
    assert (await once(local_manager, planner))["status"] == "done"
    assert (await once(local_manager, planner, 1))["status"] == "unchanged"
    assert len(planner.calls) == 1
    assert await native.active(engine) == {a, b, *others}


async def test_invalid_or_failed_decisions_never_mean_keep(session, local_manager):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    await start(plugin)
    before = await native.facts(engine)
    planner = Local()
    planner.livingmemory_offline = False
    with pytest.raises(PermissionError):
        await once(local_manager, planner)
    planner.livingmemory_offline = True
    for i, bad in enumerate(
        (
            "",
            '{"groups":[],"groups":[]}',
            '{"groups":[],"text":"new"}',
            '{"groups":[["1.1","1.1"]]}',
            '{"groups":[["1.1","45.1"]]}',
            '{"groups":[["1.1","2.1"],["3.1","2.1"]]}',
            '{"groups":[["01.1","2.1"]]}',
        )
    ):
        planner.result = bad
        assert (await once(local_manager, planner, i))["status"] == "rejected"
        assert (await once(local_manager, planner, i))["status"] == "attempted"
        assert len(planner.calls) == i + 1
    planner.result = KEEP
    assert (await once(local_manager, planner, 8))["status"] == "kept"
    assert (await once(local_manager, planner, 1))["status"] == "attempted"
    assert before == await native.facts(engine)


async def test_reentry_and_late_activity(session, local_manager):
    plugin = session[0]
    ids = await start(plugin)
    store = plugin.initializer.conversation_manager.store
    other = Local()

    class Chat(Local):
        async def __call__(self, data):
            assert (await once(local_manager, other))["status"] == "attempted"
            await w.activity(store, w.THREE)
            return LINK

    result = await asyncio.wait_for(once(local_manager, Chat()), 10)
    assert result["status"] in {"busy", "changed"}
    assert not other.calls
    assert await native.active(plugin.initializer.memory_engine) == set(ids)
    assert (await once(local_manager, other, 1))["status"] == "kept"


async def test_chat_during_staging_rolls_back(session, local_manager, monkeypatch):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    ids = await start(plugin)
    before = await native.facts(engine)
    add = engine.add_memory

    async def during(*args, **kwargs):
        key = await add(*args, **kwargs)
        await w.activity(plugin.initializer.conversation_manager.store, w.THREE)
        return key

    monkeypatch.setattr(engine, "add_memory", during)
    assert (await once(local_manager, Local(LINK)))["status"] == "changed"
    assert await native.active(engine) == set(ids)
    assert await native.facts(engine) == before
    assert (await once(local_manager, Local(), 1))["status"] == "kept"


async def test_recover_batch_after_lost_reply_and_after_undo(session, local_manager):
    await start(session[0])
    planner = Local(LINK)
    receipt = (await once(local_manager, planner))["receipt"]
    assert (await once(local_manager, planner))["receipt"] == receipt
    await local_manager.undo(receipt["batch"])
    assert (await once(local_manager, planner))["receipt"] == {
        **receipt,
        "undone": True,
    }
    assert len(planner.calls) == 1


async def test_late_planner_cannot_swallow_cancel(session, local_manager):
    plugin = session[0]
    ids = await start(plugin)
    entered = asyncio.Event()

    class Stubborn(Local):
        async def __call__(self, data):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return LINK

    job = asyncio.create_task(once(local_manager, Stubborn()))
    await asyncio.wait_for(entered.wait(), 5)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(job, 5)
    assert await native.active(plugin.initializer.memory_engine) == set(ids)
    assert (await once(local_manager, Local()))["status"] == "attempted"


async def test_cancel_while_staging_cleans_up(session, local_manager, monkeypatch):
    plugin = session[0]
    engine = plugin.initializer.memory_engine
    ids = await start(plugin)
    entered, release = asyncio.Event(), asyncio.Event()
    original = engine.add_memory

    async def pause(*a, **kw):
        key = await original(*a, **kw)
        entered.set()
        await release.wait()
        return key

    monkeypatch.setattr(engine, "add_memory", pause)
    job = asyncio.create_task(once(local_manager, Local(LINK)))
    await asyncio.wait_for(entered.wait(), 5)
    job.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(job, 5)
    assert await native.active(engine) == set(ids)
    assert (await once(local_manager, Local(), 1))["status"] == "kept"


async def test_review_and_activation_roll_back_together(
    session, local_manager, monkeypatch
):
    from astrbot_plugin_livingmemory.core import dreaming

    plugin = session[0]
    engine = plugin.initializer.memory_engine
    ids = await start(plugin)
    before = await native.facts(engine)
    finish = dreaming.finish

    def interrupted(*args):
        finish(*args)
        raise OSError("commit interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(dreaming, "finish", interrupted)
        with pytest.raises(OSError, match="commit interrupted"):
            await once(local_manager, Local(LINK))
    assert await native.active(engine) == set(ids)
    assert before == await native.facts(engine)
    assert (await once(local_manager, Local()))["status"] == "attempted"
    assert (await once(local_manager, Local(LINK), 1))["status"] == "merged"


async def test_bridge_requires_unreviewed_source_and_late_day_stops(
    session, local_manager
):
    plugin = session[0]
    ids = await start(plugin)
    assert (await once(local_manager, Local()))["status"] == "kept"
    ids += await w.seed(plugin, 1, 100)
    assert (await once(local_manager, Local(LINK), 1))["status"] == "rejected"
    now = w.THREE + 2 * DAY

    class Late(Local):
        async def __call__(self, data):
            nonlocal now
            now += DAY
            return '{"groups":[["2.1","3.1"]]}'

    assert (await local_manager.dream_once(Late(), clock=lambda: now))[
        "status"
    ] == "changed"
    assert await native.active(plugin.initializer.memory_engine) == set(ids)
    assert (await once(local_manager, Local('{"groups":[["2.1","3.1"]]}'), 3))[
        "status"
    ] == "merged"


async def test_delay_and_bad_plan_must_not_mark_seen(session, local_manager):
    plugin = session[0]
    a = await lab.insert(plugin, "甲" * 240)
    b = await lab.insert(plugin, "乙" * 220)
    ids = await start(plugin, 9)

    class Timeout(Local):
        async def __call__(self, data):
            raise asyncio.TimeoutError

    assert (await once(local_manager, Timeout()))["status"] == "timeout"
    assert (await once(local_manager, Local(LINK)))["status"] == "attempted"
    assert (await once(local_manager, Local(LINK), 1))["status"] == "rejected"
    assert await native.active(plugin.initializer.memory_engine) == {a, b, *ids}
    assert (await once(local_manager, Local(), 2))["status"] == "kept"
