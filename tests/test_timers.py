import asyncio
from contextlib import closing
from dataclasses import dataclass, replace
import json
import unittest
from unittest.mock import patch

from agent_companion.app import running_agent
from agent_companion.config import Settings
from agent_companion.protocol import (DeliveryStatus, Message, MessageDelivery, Receipt,
                                      TextDelta, ToolCall, ToolReady)
from agent_companion.runtime.end_run import END_RUN_TOOL_NAME
from agent_companion.runtime.subtasks import DELEGATE_TOOL_NAME, demo_roles
from agent_companion.runtime.timers import CANCEL_TIMER_TOOL_NAME, LIST_TIMERS_TOOL_NAME, SET_TIMER_TOOL_NAME, Timers
from agent_companion.runtime.tools import ToolContext, Tools
from agent_companion.session_scheduler import SessionScheduler, SessionSchedulers
from agent_companion.storage.sqlite import History
from test_message_support import tool_calls


@dataclass
class _Handle:
    deadline: float
    callback: object
    args: tuple
    cancelled: bool = False

    def when(self):
        return self.deadline

    def cancel(self):
        self.cancelled = True


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.handles = []

    def time(self):
        return self.now

    def call_later(self, delay, callback, *args):
        handle = _Handle(self.now + delay, callback, args)
        self.handles.append(handle)
        return handle

    def advance(self, seconds):
        self.now += seconds
        due = sorted((h for h in self.handles if h.when() <= self.now), key=lambda h: h.when())
        self.handles = [h for h in self.handles if h.when() > self.now]
        for handle in due:
            if not handle.cancelled:
                handle.callback(*handle.args)


def _event(item):
    if isinstance(item, MessageDelivery):
        assert item.intent == "trigger"
        item = item.message
    assert item.kind == "async_tool_result" and item.async_result.kind == "timer_fired"
    return {"event": item.async_result.kind, **item.async_result.payload}


async def _execute(tools, name, args, *, session="main"):
    call = ToolCall("call", name, args if isinstance(args, str) else json.dumps(args))
    return json.loads(await tools.execute(call, ToolContext(session, "run", call.id)))


class _Model:
    def __init__(self, answer):
        self.answer = answer
        self.requests = []

    async def stream(self, messages, tools, *, thinking, instructions=None):
        self.requests.append(tuple(messages))
        for event in self.answer(len(self.requests), messages):
            yield event


class _Channel:
    def __init__(self):
        self.replies = []

    async def deliver(self, reply):
        text = "".join([part async for part in reply])
        self.replies.append((reply.info.run_id, text))
        return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)


def _register_then_finish(step, messages):
    if step == 1:
        return (ToolReady(ToolCall("register", SET_TIMER_TOOL_NAME,
                                   '{"interval_seconds":30,"mode":"repeat","max_fires":3}')),)
    return (TextDelta("synthetic response"),)


class TimerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = _Clock()
        clock_patch = patch("agent_companion.runtime.timers.get_running_loop", return_value=self.clock)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)

    def make_tools(self, session="main", *, close_on_unbind=True):
        batches = []
        scheduler = SessionScheduler()
        timers = Timers(session, scheduler.submit_internal)
        self.addCleanup(timers.close)
        revoke = scheduler.bind(batches.append, on_revoke=timers.close if close_on_unbind else None)
        return Tools(timers.tools), scheduler, revoke, batches

    async def test_list_validates_no_required_parameters_and_optional_cursor(self):
        tools, _, _, _ = self.make_tools()
        self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {}), {"timers": []})
        suffix = "." + "a" * 32
        invalid_cursors = (None, 1, False, "", "0" + suffix, "01" + suffix, "1" + suffix + "\n",
                           "1" + suffix.upper(), "9" * 20 + suffix, "１" + suffix, "1" + suffix[:-1])
        for invalid in ({"session_id": "other"}, {"extra": None}, "[]", "null", '{"cursor":1,"cursor":"bad"}',
                        *({"cursor": value} for value in invalid_cursors)):
            with self.subTest(invalid=invalid):
                self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, invalid),
                                 {"error": "invalid_arguments"})
        for value in ("1" + suffix, "9" * 19 + suffix):
            self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {"cursor": value}),
                             {"error": "stale_cursor"})
        self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {}, session="other"),
                         {"error": "not_parent_session"})

    async def test_list_interval_counts_remaining_time_and_excludes_inactive(self):
        tools, _, _, batches = self.make_tools()
        repeat = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30.5, "mode": "repeat",
                                                            "max_fires": 2, "message": "synthetic note"})
        first = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
        cancelled = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 60})
        await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": cancelled["timer_id"]})

        # 先移动单调钟，不处理回调：已到期但仍活跃的条目照列，剩余时间不返回负数。
        self.clock.now = 30.125
        before = self.clock.handles.copy()
        self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {}), {"timers": [
            {"timer_id": first["timer_id"], "type": "interval", "fire_count": 0, "remaining_seconds": 0.0},
            {"timer_id": repeat["timer_id"], "type": "interval", "fire_count": 0, "remaining_seconds": 0.375},
        ]})
        self.assertEqual(self.clock.handles, before)
        self.assertEqual(batches, [])

        self.clock.advance(1)
        self.clock.now += 0.25
        self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {}), {"timers": [
            {"timer_id": repeat["timer_id"], "type": "interval", "fire_count": 1, "remaining_seconds": 30.25},
        ]})
        self.clock.advance(31)
        self.assertEqual(await _execute(tools, LIST_TIMERS_TOOL_NAME, {}), {"timers": []})

    async def test_single_and_repeat_share_one_fired_envelope_with_terminal_state(self):
        tools, _, _, batches = self.make_tools()
        single = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30.5})
        repeat = await _execute(tools, SET_TIMER_TOOL_NAME,
                                {"mode": "repeat", "interval_seconds": 31, "max_fires": 3, "message": ""})
        self.assertEqual([single["status"], repeat["status"]], ["accepted", "accepted"])
        self.assertRegex(single["timer_id"], r"^t-[0-9a-f]{10}-1$")
        self.assertEqual(repeat["timer_id"], single["timer_id"].rsplit("-", 1)[0] + "-2")
        self.clock.advance(30)
        self.assertEqual(batches, [])
        self.clock.advance(0.5)
        self.assertEqual([_event(item) for (item,) in batches], [{
            "event": "timer_fired", "timer_id": single["timer_id"], "fire_count": 1, "max_fires": 1,
            "status": "completed", "description": "单次定时器已到期并完成，不再触发。",
        }])
        self.clock.advance(100)  # 事件循环恢复时不补发积压的触发。
        self.assertEqual(len(batches), 2)
        self.clock.advance(31)
        self.clock.advance(31)
        self.clock.advance(100)
        self.assertEqual([_event(item) for (item,) in batches[1:]], [
            {"event": "timer_fired", "timer_id": repeat["timer_id"], "fire_count": index, "max_fires": 3,
             "message": "", "status": status, "description": description}
            for index, status, description in (
                (1, "active", "定时器已触发（第 1/3 次），还会继续触发。"),
                (2, "active", "定时器已触发（第 2/3 次），还会继续触发。"),
                (3, "completed", "定时器已触发（第 3/3 次），已达到最大次数，不再触发。"),
            )
        ])
        for result in (single, repeat):
            self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": result["timer_id"]}),
                             {"status": "not_active"})

    async def test_ids_are_not_reused_after_cancellation_expiry_or_rebind(self):
        scheduler = SessionScheduler()
        batches = []
        with patch("agent_companion.runtime.timers.token_hex", side_effect=("a1b2c3d4e5", "0a1b2c3d4e")):
            first = Timers("main", scheduler.submit_internal)
            self.addCleanup(first.close)
            revoke = scheduler.bind(batches.append, on_revoke=first.close)
            tools = Tools(first.tools)
            initial = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
            self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": initial["timer_id"]}),
                             {"status": "cancelled"})
            expires = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
            self.clock.advance(30)
            self.assertEqual([_event(item)["timer_id"] for (item,) in batches], [expires["timer_id"]])
            old = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
            self.assertEqual([item["timer_id"] for item in (initial, expires, old)],
                             [f"t-a1b2c3d4e5-{count}" for count in range(1, 4)])
            revoke()

            rebound = Timers("main", scheduler.submit_internal)
            self.addCleanup(rebound.close)
            scheduler.bind(batches.append, on_revoke=rebound.close)
            tools = Tools(rebound.tools)
            fresh = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
            self.assertEqual(fresh["timer_id"], "t-0a1b2c3d4e-1")
            for item in (initial, expires, old):
                self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": item["timer_id"]}),
                                 {"status": "not_active"})
            self.clock.advance(30)
            self.assertEqual([_event(item)["timer_id"] for (item,) in batches],
                             [expires["timer_id"], fresh["timer_id"]])

    async def test_invalid_arguments_do_not_register_timers(self):
        tools, _, _, _ = self.make_tools()
        invalid_sets = [{}, {"interval_seconds": 30, "extra": "synthetic"},
                        *({"interval_seconds": value} for value in (True, "30", 0, -1, None, 10**400)),
                        '{"interval_seconds":1e309}', '{"interval_seconds":NaN}',
                        *({"interval_seconds": 30, "mode": value} for value in (None, [], "Once", "loop")),
                        {"interval_seconds": 30, "mode": "once", "max_fires": 1},
                        {"interval_seconds": 30, "max_fires": None},
                        {"interval_seconds": 30, "mode": "repeat"},
                        *({"interval_seconds": 30, "mode": "repeat", "max_fires": value}
                          for value in (True, 0, -1, 1.0, "1", None, 101)),
                        *({"interval_seconds": 30, "message": value} for value in (None, 123, []))]
        for args in invalid_sets:
            with self.subTest(args=args):
                self.assertEqual(await _execute(tools, SET_TIMER_TOOL_NAME, args), {"error": "invalid_arguments"})
        for args in ({}, {"timer_id": True}, {"timer_id": ""}, {"timer_id": " "}, {"timer_id": "x", "extra": 1}):
            self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, args), {"error": "invalid_arguments"})
        self.assertEqual(self.clock.handles, [])

    async def test_interval_minimum_applies_to_both_modes(self):
        tools, _, _, _ = self.make_tools()
        spec = next(spec for spec in tools.specs if spec.name == SET_TIMER_TOOL_NAME)
        self.assertEqual(spec.parameters["properties"]["interval_seconds"]["minimum"], 30)
        for mode_args in ({}, {"mode": "repeat", "max_fires": 1}):
            with self.subTest(mode=mode_args.get("mode", "once")):
                rejected = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 29.9, **mode_args})
                self.assertEqual(rejected, {"error": "invalid_arguments"})
                accepted = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30, **mode_args})
                self.assertEqual(accepted["status"], "accepted")

    async def test_repeat_accepts_exact_interval_and_count_bounds(self):
        tools, _, _, batches = self.make_tools()
        for count in (1, 100):
            result = await _execute(tools, SET_TIMER_TOOL_NAME,
                                    {"interval_seconds": 30, "mode": "repeat", "max_fires": count})
            self.assertEqual(result["status"], "accepted")
        self.clock.advance(30)
        events = [_event(item) for (item,) in batches]
        self.assertEqual([(event["max_fires"], event["status"]) for event in events],
                         [(1, "completed"), (100, "active")])

    async def test_capacity_is_shared_by_modes_and_released_on_cancel_or_completion(self):
        tools, _, _, batches = self.make_tools()
        repeat = {"interval_seconds": 31, "mode": "repeat", "max_fires": 2}
        single = {"interval_seconds": 30.25}
        registrations = [await _execute(tools, SET_TIMER_TOOL_NAME, args) for args in (single, repeat) * 4]
        self.assertTrue(all(result["status"] == "accepted" for result in registrations))
        for args in (single, repeat):
            self.assertEqual(await _execute(tools, SET_TIMER_TOOL_NAME, args), {"error": "timer_capacity_reached"})
        self.assertEqual(await _execute(tools, SET_TIMER_TOOL_NAME, {**repeat, "max_fires": 101}),
                         {"error": "invalid_arguments"})

        self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": registrations[1]["timer_id"]}),
                         {"status": "cancelled"})
        replacement = await _execute(tools, SET_TIMER_TOOL_NAME, repeat)
        self.assertEqual(replacement["status"], "accepted")
        self.assertEqual(await _execute(tools, SET_TIMER_TOOL_NAME, single), {"error": "timer_capacity_reached"})

        self.clock.advance(30.25)
        self.assertEqual([(_event(item)["timer_id"], _event(item)["status"]) for (item,) in batches],
                         [(result["timer_id"], "completed") for result in registrations[::2]])
        for _ in range(4):
            self.assertEqual((await _execute(tools, SET_TIMER_TOOL_NAME, single))["status"], "accepted")
        self.assertEqual(await _execute(tools, SET_TIMER_TOOL_NAME, single), {"error": "timer_capacity_reached"})

    async def test_cancel_only_own_timer_and_keep_already_buffered_event(self):
        tools, scheduler, _, batches = self.make_tools()
        other_tools, _, _, other_batches = self.make_tools("other")
        result = await _execute(tools, SET_TIMER_TOOL_NAME,
                                {"interval_seconds": 30, "mode": "repeat", "max_fires": 3, "message": "合成内容"})
        args = {"timer_id": result["timer_id"]}
        scheduler.session_input(input_active=True)
        self.clock.advance(30)
        self.assertFalse(batches)
        self.assertEqual(await _execute(other_tools, CANCEL_TIMER_TOOL_NAME, args, session="other"),
                         {"status": "not_active"})
        self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, args, session="other"),
                         {"status": "not_active"})
        self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, args), {"status": "cancelled"})
        self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, args), {"status": "not_active"})
        self.clock.advance(100)
        scheduler.session_input(input_active=False)
        (item,), = batches
        self.assertEqual((_event(item)["fire_count"], _event(item)["message"]), (1, "合成内容"))
        self.assertFalse(other_batches)

    async def test_scheduler_rejection_stops_repeat_without_retry(self):
        tools, scheduler, revoke, batches = self.make_tools(close_on_unbind=False)
        result = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30, "mode": "repeat", "max_fires": 3})
        revoke()
        self.clock.advance(30)
        scheduler.bind(batches.append)
        self.clock.advance(100)
        self.assertEqual(self.clock.handles, [])
        self.assertFalse(batches)
        self.assertEqual(await _execute(tools, CANCEL_TIMER_TOOL_NAME, {"timer_id": result["timer_id"]}),
                         {"status": "not_active"})

    async def test_repeat_keeps_counting_when_scheduler_handoff_fails_once(self):
        attempts, delivered = [], []

        def submit(batch):
            attempts.append(batch)
            if len(attempts) == 1:
                raise RuntimeError("synthetic callback body")
            delivered.extend(batch)

        scheduler = SessionScheduler()
        timers = Timers("main", scheduler.submit_internal)
        self.addCleanup(scheduler.bind(submit, on_revoke=timers.close))
        tools = Tools(timers.tools)
        result = await _execute(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30, "mode": "repeat", "max_fires": 2})
        with self.assertLogs("agent_companion.session_scheduler", level="WARNING") as logs:
            self.clock.advance(30)
        self.assertIn("error_type=RuntimeError", logs.output[0])
        self.assertNotIn("synthetic callback body", logs.output[0])
        self.assertEqual(len(attempts), 1)
        self.assertFalse(delivered)

        self.clock.advance(30)
        self.clock.advance(100)
        scheduler.session_input()
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], (delivered[0],))
        events = [_event(item) for item in delivered]
        self.assertEqual([(event["timer_id"], event["fire_count"], event["status"]) for event in events],
                         [(result["timer_id"], 1, "active"), (result["timer_id"], 2, "completed")])

    async def test_timer_is_an_internal_input_and_wakes_an_idle_runtime_after_voice(self):
        def answer(step, messages):
            if step == 3:
                event = _event(messages[-1])
                return (ToolReady(ToolCall("stop", CANCEL_TIMER_TOOL_NAME, json.dumps({"timer_id": event["timer_id"]}))),)
            return _register_then_finish(step, messages)

        schedulers = SessionSchedulers()
        scheduler = schedulers.get_or_create("main")
        model, channel = _Model(answer), _Channel()
        with closing(History(":memory:")) as history:
            async with running_agent(Settings(), history, model, channel, session_id="main",
                                     schedulers=schedulers, roles=demo_roles()) as (runtime, _):
                scheduler.session_input((MessageDelivery(Message("user", "synthetic registration"), "trigger"),))
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertIsNone(runtime._worker)
                self.assertIsNone(runtime.last_failure)
                self.assertEqual(len(model.requests), 2)
                scheduler.session_input(input_active=True)
                self.clock.advance(30)
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertEqual(len(model.requests), 2)
                scheduler.session_input(input_active=False)
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertIsNone(runtime.last_failure)
                self.assertEqual(len(model.requests), 4)
                tool_results = {call.id: json.loads(call.result) for call in tool_calls(model.requests[-1])}
                self.assertEqual(tool_results["stop"], {"status": "cancelled"})
                self.assertEqual(_event(model.requests[2][-1])["timer_id"], tool_results["register"]["timer_id"])
                self.assertNotEqual(channel.replies[0][0], channel.replies[1][0])
                self.clock.advance(100)
                self.assertEqual(len(model.requests), 4)

    async def test_end_run_settles_timer_and_allows_later_wakeup(self):
        def answer(step, messages):
            if step == 1:
                return (ToolReady(ToolCall("finish", END_RUN_TOOL_NAME, "{}")),
                        ToolReady(ToolCall("register", SET_TIMER_TOOL_NAME, '{"interval_seconds":30}')))
            self.assertEqual(_event(messages[-1])["timer_id"], registered["timer_id"])
            return (TextDelta("定时器已唤醒新一轮"), ToolReady(ToolCall("finish-wake", END_RUN_TOOL_NAME, "{}")))

        roles = demo_roles()
        roles["main"] = replace(roles["main"], tools=(SET_TIMER_TOOL_NAME, END_RUN_TOOL_NAME))
        model, channel = _Model(answer), _Channel()
        with closing(History(":memory:")) as history:
            async with running_agent(Settings(), history, model, channel, session_id="main", roles=roles) as (runtime, _):
                runtime.submit_messages((MessageDelivery(Message("user", "启动定时器"), "trigger"),))
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertEqual((len(model.requests), channel.replies, runtime.last_failure), (1, [], None))
                first, = history.outcomes("main")
                run = history.agent_run(first.run_id)
                self.assertEqual((run.status, run.result, run.error), ("completed", None, None))
                stored = tool_calls(row.message for row in history.read_after("main"))
                registered = json.loads(next(call.result for call in stored if call.id == "register"))
                self.assertEqual(registered["status"], "accepted")

                self.clock.advance(30)
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertIsNone(runtime.last_failure)
                (_, second) = history.outcomes("main")
                self.assertNotEqual(first.run_id, second.run_id)
                self.assertEqual(channel.replies, [(second.run_id, "定时器已唤醒新一轮")])

    async def test_two_timer_wakes_can_delegate_and_rearm_without_new_user_input(self):
        def answer(step, messages):
            last = messages[-1]
            if last.kind == "user" and last.text == "安排任务":
                return (ToolReady(ToolCall("register", SET_TIMER_TOOL_NAME,
                                           '{"interval_seconds":30,"message":"work"}')),)
            if last.async_result is not None and last.async_result.kind == "timer_fired":
                stage = _event(last)["message"]
                delegate = ToolReady(ToolCall(f"delegate-{stage}", DELEGATE_TOOL_NAME,
                                               json.dumps({"agent": "general", "prompt": stage})))
                if stage == "work":
                    return (delegate, ToolReady(ToolCall("rearm", SET_TIMER_TOOL_NAME,
                                                         '{"interval_seconds":31,"message":"review"}')))
                return (delegate,)
            if last.kind == "user" and last.text in ("work", "review"):
                return (TextDelta(f"finished {last.text}"),)
            return (TextDelta("done"),)

        def parent_state(history):
            messages = [entry.message for entry in history.read_after("main")]
            results = {call.id: json.loads(call.result) for call in tool_calls(messages)}
            pending_events = [message.async_result for message in messages if message.async_result is not None]
            return results, pending_events

        with closing(History(":memory:")) as history:
            async with running_agent(Settings(), history, _Model(answer), _Channel(), session_id="main",
                                     roles=demo_roles()) as (runtime, tree):
                runtime.submit_messages((MessageDelivery(Message("user", "安排任务"), "trigger"),))
                await asyncio.wait_for(tree.wait_idle(), 2)
                self.assertEqual(set(parent_state(history)[0]), {"register"})

                self.clock.advance(30)
                await asyncio.wait_for(tree.wait_idle(), 2)
                results, _ = parent_state(history)
                self.assertEqual(set(results), {"register", "delegate-work", "rearm"})
                self.assertEqual(results["delegate-work"]["status"], "accepted")
                self.assertEqual(results["rearm"]["status"], "accepted")

                self.clock.advance(31)
                await asyncio.wait_for(tree.wait_idle(), 2)
                results, events = parent_state(history)
                self.assertEqual(results["delegate-review"]["status"], "accepted")
                self.assertEqual([(event.kind, event.payload.get("message", event.payload.get("result")))
                                  for event in events], [("timer_fired", "work"), ("agent_reply", "finished work"),
                                                         ("timer_fired", "review"), ("agent_reply", "finished review")])

    async def test_running_runtime_can_receive_timer_in_its_tool_continuation(self):
        def answer(step, messages):
            if step == 3:
                self.clock.advance(30)
                return (TextDelta("before continuation"),
                        ToolReady(ToolCall("stop", CANCEL_TIMER_TOOL_NAME, json.dumps({"timer_id": timer_id}))))
            return _register_then_finish(step, messages)

        schedulers = SessionSchedulers()
        scheduler = schedulers.get_or_create("main")
        model, channel = _Model(answer), _Channel()
        with closing(History(":memory:")) as history:
            async with running_agent(Settings(), history, model, channel, session_id="main",
                                     schedulers=schedulers, roles=demo_roles()) as (runtime, _):
                scheduler.session_input((MessageDelivery(Message("user", "synthetic registration"), "trigger"),))
                await asyncio.wait_for(runtime.wait_idle(), 2)
                timer_id = json.loads(model.requests[-1][-1].tool_calls[-1].result)["timer_id"]
                scheduler.session_input((MessageDelivery(Message("user", "synthetic follow-up"), "trigger"),))
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertIsNone(runtime.last_failure)
                self.assertEqual(len(model.requests), 4)
                self.assertEqual(_event(model.requests[-1][-1])["timer_id"], timer_id)
                before, after = channel.replies[-2:]
                self.assertEqual(before[1], "before continuation")
                self.assertEqual(before[0], after[0])

    async def test_close_or_early_revoke_cancels_handles_before_rebind(self):
        schedulers = SessionSchedulers()
        for early_revoke in (False, True):
            with self.subTest(early_revoke=early_revoke), closing(History(":memory:")) as history:
                model = _Model(_register_then_finish)
                scheduler = schedulers.get_or_create("main")
                async with running_agent(Settings(), history, model, _Channel(), session_id="main",
                                         schedulers=schedulers, roles=demo_roles()) as (runtime, _):
                    scheduler.session_input((MessageDelivery(Message("user", "synthetic registration"), "trigger"),))
                    await asyncio.wait_for(runtime.wait_idle(), 2)
                    handle, = self.clock.handles
                    self.assertFalse(handle.cancelled)
                    if early_revoke:
                        scheduler.input_revoker()()
                        self.assertTrue(handle.cancelled)
                self.assertTrue(handle.cancelled)
                next_model = _Model(_register_then_finish)
                async with running_agent(Settings(), history, next_model, _Channel(), session_id="main",
                                         schedulers=schedulers, roles=demo_roles()) as (runtime, _):
                    self.clock.advance(100)
                    await asyncio.wait_for(runtime.wait_idle(), 2)
                    self.assertFalse(next_model.requests)


class RealTimerTest(unittest.IsolatedAsyncioTestCase):
    async def test_event_loop_timer_reaches_scheduler(self):
        loop = asyncio.get_running_loop()
        received = loop.create_future()
        scheduler = SessionScheduler()
        with patch("agent_companion.runtime.timers.get_running_loop") as timer_loop:
            call_later = timer_loop.return_value.call_later
            call_later.side_effect = lambda _delay, callback, *args: loop.call_later(0, callback, *args)
            timers = Timers("main", scheduler.submit_internal)
            self.addCleanup(scheduler.bind(received.set_result, on_revoke=timers.close))
            result = await _execute(Tools(timers.tools), SET_TIMER_TOOL_NAME, {"interval_seconds": 30, "mode": "once"})
        call_later.assert_called_once_with(30, timers._fire, result["timer_id"])
        self.assertFalse(received.done())
        item, = await asyncio.wait_for(received, 2)
        self.assertEqual(_event(item)["timer_id"], result["timer_id"])
