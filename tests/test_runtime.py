import asyncio
from dataclasses import replace
import json
import sqlite3
import unittest
from unittest.mock import patch

from agent_companion.config import RuntimeSettings
from agent_companion.images import save_image
from agent_companion.models.deepseek import MODEL_NAME, DeepSeek, _replay_key, build_request
from agent_companion.protocol import (AssistantPartsReady, AsyncToolResult, DeliveryStatus, Message, MessageDelivery, ModelClosing, ModelError,
                                      PrivateData, Reasoning, Receipt,
                                      ReplyDelivery, Text, TextDelta, ToolCall,
                                      ToolReady, ToolSpec, UserSource)
from agent_companion.runtime.context import PreparedContext
from agent_companion.runtime.end_run import END_RUN_TOOL, END_RUN_TOOL_NAME
from agent_companion.runtime.engine import Runtime
from agent_companion.runtime.tools import Tool, Tools
from agent_companion.session_scheduler import SessionScheduler
from agent_companion.storage.sqlite import History, Summary
from test_message_support import PNG_BYTES, assistant_message, image_workspace, reasoning_parts, tool_calls


SPEC = ToolSpec("test", "模拟工具", {"type": "object", "properties": {}})
CALL = ToolCall("call-1", "test", "{}")
END_RUN_CALL = ToolCall("finish", END_RUN_TOOL_NAME, "{}")


class ScriptModel:
    def __init__(self, *scripts):
        self.scripts = iter(scripts)
        self.requests = []

    async def stream(self, messages, tools, *, thinking, instructions=None):
        self.requests.append((list(messages), tools, thinking))
        async for event in next(self.scripts)():
            yield event


def events(*items):
    async def stream():
        for item in items:
            yield item
    return stream


class Channel:
    def __init__(self, receipt=None):
        self.receipt = receipt
        self.replies = []

    async def deliver(self, reply):
        text = "".join([part async for part in reply])
        self.replies.append((reply.info, text))
        if self.receipt is not None:
            return self.receipt(reply.info, text)
        return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)


class RuntimeTest(unittest.IsolatedAsyncioTestCase):
    def setup_runtime(self, model, channel, **kw):
        history = History(":memory:")
        self.addCleanup(history.close)
        runtime = Runtime("main", history, model, channel, **kw)
        self.addAsyncCleanup(runtime.close)
        return runtime, history

    async def idle(self, runtime):
        await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertIsNone(runtime.last_failure)

    def test_quick_reply_mode_requires_end_run_in_direct_runtime(self):
        with self.assertRaisesRegex(ValueError, "quick_reply_mode.*end_run"):
            self.setup_runtime(ScriptModel(), Channel(), quick_reply_mode=True)

    async def test_quick_reply_mode_blocks_until_nonblank_body_even_across_rounds(self):
        executed = []

        async def tool(args, context):
            executed.append(context.call_id)
            return "done"

        async def end(args, context):
            executed.append(context.call_id)
            return await END_RUN_TOOL.handler(args, context)

        blocked_end = replace(END_RUN_CALL, id="blocked-end")
        second = replace(CALL, id="blocked-again")
        allowed = replace(CALL, id="allowed")
        private = Reasoning(PrivateData(bytes(16), b"not visible text"))

        class ClosingModel(ScriptModel):
            def stream(self, messages, tools, *, thinking, instructions=None):
                # 将原流交给 Runtime，避免脚本包装器把关闭异常留到生成器回收时才抛出。
                self.requests.append((list(messages), tools, thinking))
                return next(self.scripts)()

        async def complete_before_cleanup_failure():
            try:
                yield ToolReady(second)
                yield ModelClosing(complete=True)
            finally:
                raise ModelError("transport_close_timeout")

        model = ClosingModel(
            events(),
            events(ToolReady(blocked_end), ToolReady(CALL), TextDelta(" \t\n"),
                   AssistantPartsReady((private, blocked_end, CALL, Text(" \t\n")))),
            complete_before_cleanup_failure,
            events(TextDelta("正在处理")),
            events(ToolReady(allowed), ToolReady(END_RUN_CALL)),
        )
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, quick_reply_mode=True,
                                              tools=Tools([replace(END_RUN_TOOL, handler=end), Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "请求"), "trigger")])
        with self.assertLogs("agent_companion.runtime.engine", level="WARNING") as logs:
            await self.idle(runtime)
        self.assertIn("model cleanup failed (transport_close_timeout)", "\n".join(logs.output))

        outcomes = history.outcomes("main")
        self.assertEqual(len(outcomes), 5)
        self.assertEqual(len({outcome.run_id for outcome in outcomes}), 1)
        self.assertEqual(executed, [allowed.id, END_RUN_CALL.id])
        self.assertEqual([text for _, text in channel.replies], ["正在处理"])
        rejected = {"error": "reply_required", "message": "必须先回应用户再调用工具"}
        for request_index, ids in ((2, [blocked_end.id, CALL.id]), (3, [second.id])):
            assistant = model.requests[request_index][0][-1]
            self.assertEqual(assistant.text, "")
            self.assertEqual([(call.id, json.loads(call.result)) for call in assistant.tool_calls],
                             [(call_id, rejected) for call_id in ids])

    async def test_quick_reply_mode_preserves_serial_tool_order_across_text_frame(self):
        executed = []

        async def tool(args, context):
            executed.append(context.call_id)
            return "done"

        second = replace(CALL, id="second")
        third = replace(CALL, id="third")

        async def stream():
            yield ToolReady(CALL)
            await asyncio.sleep(0)  # 让第一个工具先进入等待状态。
            self.assertEqual(executed, [])
            yield ToolReady(second)  # 第二个调用和正文同步到达，不能抢锁。
            yield TextDelta("正在处理")
            yield ToolReady(third)  # 门禁解除后的新调用也不能插队。
            yield ToolReady(END_RUN_CALL)

        runtime, _ = self.setup_runtime(ScriptModel(stream), Channel(), quick_reply_mode=True,
                                        tools=Tools([END_RUN_TOOL, Tool(SPEC, tool, serial_per_request=True)]))
        runtime.submit_messages([MessageDelivery(Message("user", "请求"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(executed, [CALL.id, second.id, third.id])

    async def test_quick_reply_mode_skips_deferred_tool_if_model_times_out_before_task_runs(self):
        loop = asyncio.get_running_loop()
        now, offset = loop.time, 0
        executed = []
        immediate = replace(CALL, id="post-text")

        async def tool(args, context):
            executed.append(context.call_id)
            return "done"

        async def stream():
            nonlocal offset
            yield ToolReady(CALL)
            await asyncio.sleep(0)
            yield TextDelta("正在处理")
            yield ToolReady(immediate)
            offset = .75  # 正文到达后不让出事件循环，读取 EOF 时已超时。

        runtime, history = self.setup_runtime(ScriptModel(stream), Channel(), quick_reply_mode=True,
                                              tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]))
        with (patch.object(loop, "time", lambda: now() + offset),
              patch("agent_companion.runtime.engine._MODEL_RETRY_BUDGET", .5)):
            runtime.submit_messages([MessageDelivery(Message("user", "请求"), "trigger")])
            await asyncio.wait_for(runtime.wait_idle(), 2)

        self.assertEqual(runtime.last_failure, "model_timeout")
        self.assertEqual(executed, [immediate.id])  # 未因门禁等待的合法派发不改变。
        calls = history.read_after("main")[-1].message.tool_calls
        self.assertEqual([(call.id, call.result) for call in calls],
                         [(CALL.id, '{"error":"tool_cancelled"}'), (immediate.id, "done")])

    async def test_quick_reply_mode_rechecks_delayed_serial_tool_at_lock_entry(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                loop = asyncio.get_running_loop()
                now, offset = loop.time, 0
                first_started, release = asyncio.Event(), asyncio.Event()
                executed = []
                second = replace(CALL, id="second")

                async def tool(args, context):
                    executed.append(context.call_id)
                    if context.call_id == CALL.id:
                        first_started.set()
                        await release.wait()
                    return "done"

                def expire_and_release():
                    nonlocal offset
                    offset = .75
                    release.set()

                async def stream():
                    yield ToolReady(CALL)
                    yield ToolReady(second)
                    yield TextDelta("正在处理")
                    if complete:
                        yield ToolReady(END_RUN_CALL)
                    await first_started.wait()
                    if complete:
                        loop.call_soon(expire_and_release)  # 正常 EOF 后才越过原截止。
                    else:
                        expire_and_release()  # 第二个调用排在锁后，EOF 前越过截止。

                runtime, history = self.setup_runtime(
                    ScriptModel(stream), Channel(), quick_reply_mode=True,
                    tools=Tools([END_RUN_TOOL, Tool(SPEC, tool, serial_per_request=True)]))
                with (patch.object(loop, "time", lambda: now() + offset),
                      patch("agent_companion.runtime.engine._MODEL_RETRY_BUDGET", .5)):
                    runtime.submit_messages([MessageDelivery(Message("user", "请求"), "trigger")])
                    await asyncio.wait_for(runtime.wait_idle(), 2)

                self.assertEqual(runtime.last_failure, None if complete else "model_timeout")
                self.assertEqual(executed, [CALL.id, second.id] if complete else [CALL.id])
                result = history.read_after("main")[-1].message.tool_calls[1].result
                self.assertEqual(result, "done" if complete else '{"error":"tool_cancelled"}')

    async def test_quick_reply_mode_handles_either_frame_order_without_waiting_for_end_or_receipt(self):
        for tool_first in (False, True):
            with self.subTest(tool_first=tool_first):
                started, published = asyncio.Event(), asyncio.Event()

                async def tool(args, context):
                    started.set()
                    return "done"

                class StreamingChannel(Channel):
                    async def deliver(self, reply):
                        prefix = await anext(reply)
                        published.set()
                        text = prefix + "".join([part async for part in reply])
                        self.replies.append((reply.info, text))
                        return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)

                async def stream():
                    if tool_first:
                        yield ToolReady(CALL)
                        await asyncio.sleep(0)
                        self.assertFalse(started.is_set())
                    yield TextDelta("马上处理")
                    if not tool_first:
                        yield ToolReady(CALL)
                    await published.wait()
                    await started.wait()  # 工具不能等模型终态或通道回执。
                    yield ToolReady(END_RUN_CALL)

                channel = StreamingChannel()
                model = ScriptModel(stream)
                runtime, _ = self.setup_runtime(model, channel, quick_reply_mode=True,
                                                tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]))
                runtime.submit_messages([MessageDelivery(Message("user", "请求"), "trigger")])
                await self.idle(runtime)
                self.assertEqual([text for _, text in channel.replies], ["马上处理"])

    async def test_quick_reply_mode_rearms_for_new_user_input_in_same_run(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def tool(args, context):
            started.set()
            await release.wait()
            return "done"

        model = ScriptModel(events(TextDelta("已收到第一个请求"), ToolReady(CALL)),
                            events(ToolReady(replace(END_RUN_CALL, id="too-early"))),
                            events(TextDelta("已收到第二个请求"), ToolReady(END_RUN_CALL)))
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, quick_reply_mode=True,
                                              tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "第一个请求"), "trigger")])
        await asyncio.wait_for(started.wait(), 2)
        runtime.submit_messages([MessageDelivery(Message("user", "第二个请求"), "trigger")])
        release.set()
        await self.idle(runtime)

        self.assertEqual(model.requests[1][0][-1], Message("user", "第二个请求"))
        self.assertEqual(json.loads(model.requests[2][0][-1].tool_calls[0].result)["message"],
                         "必须先回应用户再调用工具")
        outcomes = history.outcomes("main")
        self.assertEqual((len(outcomes), len({outcome.run_id for outcome in outcomes})), (3, 1))
        self.assertEqual([text for _, text in channel.replies], ["已收到第一个请求", "已收到第二个请求"])

    async def test_quick_reply_mode_allows_other_inputs_and_default_keeps_immediate_dispatch(self):
        human = Message("user", "真实输入")
        internal = Message("user", "内部输入", source=UserSource("internal"))
        envelope = Message("async_tool_result", async_result=AsyncToolResult("future_tool", {}, text="异步工具结果"))
        for deliveries, mode in (
                ((MessageDelivery(human, "trigger"),), False),
                ((MessageDelivery(internal, "trigger"),), True),
                ((MessageDelivery(envelope, "trigger"),), True),
                ((), True)):
            with self.subTest(mode=mode, kinds=[delivery.message.kind for delivery in deliveries]):
                started = asyncio.Event()

                async def tool(args, context):
                    started.set()
                    return "done"

                async def stream():
                    yield ToolReady(CALL)
                    await started.wait()  # 不相关的输入不得让工具等到终态。
                    yield ToolReady(END_RUN_CALL)

                model = ScriptModel(stream)
                options = {"quick_reply_mode": True} if mode else {}
                runtime, history = self.setup_runtime(model, Channel(), tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]),
                                                      **options)
                history.append("main", [Message("user", "旧的用户输入")])
                if deliveries:
                    runtime.submit_messages(deliveries)
                else:
                    runtime.trigger_run()
                await self.idle(runtime)
                self.assertTrue(started.is_set())
                self.assertEqual(len(model.requests), 1)

    async def test_quick_reply_mode_arms_when_recorded_human_first_enters_model(self):
        for wake in ("same-batch", "async-input", "no-message"):
            with self.subTest(wake=wake):
                human = Message("user", "仅录入的真人消息")
                record = MessageDelivery(human, "record")
                notice = MessageDelivery(Message("async_tool_result", async_result=AsyncToolResult("generic", {})),
                                         "trigger")
                rejected = replace(END_RUN_CALL, id="rejected")
                model = ScriptModel(events(ToolReady(rejected)),
                                    events(TextDelta("看到了"), ToolReady(END_RUN_CALL)),
                                    events(ToolReady(replace(END_RUN_CALL, id="finish-later"))))
                runtime, history = self.setup_runtime(model, Channel(), quick_reply_mode=True,
                                                      tools=Tools([END_RUN_TOOL]))
                if wake == "same-batch":
                    runtime.submit_messages([record, notice])
                else:
                    runtime.submit_messages([record])
                    await self.idle(runtime)
                    self.assertEqual(model.requests, [])  # record 本身不唤醒。
                    if wake == "async-input":
                        runtime.submit_messages([notice])
                    else:
                        runtime.trigger_run()
                await self.idle(runtime)

                self.assertIn(human, model.requests[0][0])
                self.assertEqual(json.loads(model.requests[1][0][-1].tool_calls[0].result)["error"],
                                 "reply_required")
                runtime.submit_messages([notice])
                await self.idle(runtime)
                self.assertIn(human, model.requests[2][0])  # 作为历史再次出现，但不会重复开启门禁。
                self.assertEqual(len(history.outcomes("main")), 3)
                self.assertEqual(json.loads(history.read_after("main")[-1].message.tool_calls[0].result),
                                 {"status": "accepted"})

    async def test_quick_reply_mode_does_not_arm_for_input_only_in_summary(self):
        human = Message("user", "摘要覆盖的真人消息")
        model = ScriptModel(events(ToolReady(END_RUN_CALL)))
        runtime, history = self.setup_runtime(model, Channel(), quick_reply_mode=True, tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(human, "record")])
        await self.idle(runtime)
        self.assertEqual(model.requests, [])
        covered, = history.read_after("main")
        history.save_summary("main", Summary(covered.message_id, "摘要内容"))
        runtime.trigger_run()
        await self.idle(runtime)

        self.assertEqual(model.requests[0][0], [Message("compaction_summary", "摘要内容")])
        self.assertEqual(json.loads(history.read_after("main")[-1].message.tool_calls[0].result),
                         {"status": "accepted"})

    async def test_quick_reply_mode_keeps_fresh_input_through_preemption_and_retry(self):
        started, release = asyncio.Event(), asyncio.Event()
        assemble = PreparedContext.assemble

        async def hold_first(prepared, workspace):
            if not started.is_set():
                started.set()
                await release.wait()
            return await assemble(prepared, workspace)

        async def transport_failed():
            raise ModelError("transport_error")
            yield

        human = Message("user", "尚未入模的真人消息")
        rejected = replace(END_RUN_CALL, id="rejected")
        model = ScriptModel(transport_failed, events(ToolReady(rejected)),
                            events(TextDelta("看到了"), ToolReady(END_RUN_CALL)))
        runtime, history = self.setup_runtime(model, Channel(), quick_reply_mode=True, tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(human, "record")])
        await self.idle(runtime)
        with (patch.object(PreparedContext, "assemble", hold_first),
              patch("agent_companion.runtime.engine._MODEL_RETRY_INITIAL_DELAY", 0)):
            runtime.trigger_run()
            await asyncio.wait_for(started.wait(), 2)
            runtime.submit_messages([MessageDelivery(Message("state_event", "非用户唤醒"), "trigger")])
            release.set()
            await self.idle(runtime)

        self.assertEqual(len(model.requests), 3)
        self.assertEqual(model.requests[0][0], model.requests[1][0])
        self.assertIn(human, model.requests[0][0])
        self.assertEqual(json.loads(model.requests[2][0][-1].tool_calls[0].result)["error"], "reply_required")
        self.assertEqual(len(history.outcomes("main")), 2)

    async def test_quick_reply_mode_does_not_start_waiting_tools_on_timeout_failure_or_interruption(self):
        for terminal in ("model_timeout", "model_failed", "model_interrupted"):
            with self.subTest(terminal=terminal):
                now_waiting, released = asyncio.Event(), asyncio.Event()
                executed = []

                async def tool(args, context):
                    executed.append(context.call_id)
                    return "should not run"

                async def incomplete():
                    yield ToolReady(CALL)
                    now_waiting.set()
                    if terminal == "model_failed":
                        await released.wait()
                        raise ModelError("truncated_stream")
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        yield TextDelta("取消后迟到的正文")
                        raise

                model = ScriptModel(incomplete, events(TextDelta("新回复"), ToolReady(END_RUN_CALL)))
                channel = Channel()
                runtime, history = self.setup_runtime(model, channel, quick_reply_mode=True,
                                                      tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]),
                                                      settings=RuntimeSettings(model_idle_timeout=.05))
                runtime.submit_messages([MessageDelivery(Message("user", "旧输入"), "trigger")])
                await asyncio.wait_for(now_waiting.wait(), 2)
                runtime.submit_messages([MessageDelivery(Message("user", "新输入"), "trigger",
                                                         voice_transcript=terminal == "model_interrupted")])
                released.set()
                await self.idle(runtime)
                self.assertEqual([outcome.model_status for outcome in history.outcomes("main")], [terminal, "complete"])
                self.assertEqual(executed, [])
                self.assertEqual([text for _, text in channel.replies], ["新回复"])
                self.assertEqual(json.loads(model.requests[1][0][1].tool_calls[0].result), {"error": "tool_cancelled"})

    async def test_end_run_settles_batch_at_round_limit_and_leaves_input_for_new_run(self):
        started, release = asyncio.Event(), asyncio.Event()
        executed = []

        async def tool(args, context):
            executed.append((context.call_id, context.run_id))
            started.set()
            await release.wait()
            return '{"error":"not_active"}'

        again = replace(END_RUN_CALL, id="finish-again")
        model = ScriptModel(events(ToolReady(END_RUN_CALL), ToolReady(CALL), ToolReady(again)),
                            events(TextDelta("下一轮正文"), ToolReady(END_RUN_CALL)))
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]),
                                              settings=RuntimeSettings(max_tool_rounds=1))
        runtime.submit_messages([MessageDelivery(Message("user", "首轮输入"), "trigger")])
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual((len(model.requests), channel.replies), (1, []))
        runtime.submit_messages([MessageDelivery(Message("user", "排队输入"), "trigger")])
        release.set()
        await self.idle(runtime)

        first, second = history.outcomes("main")
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual(executed, [(CALL.id, first.run_id)])
        self.assertEqual((first.model_status, first.delivery_status), ("complete", None))
        self.assertEqual([(info.run_id, text) for info, text in channel.replies], [(second.run_id, "下一轮正文")])
        first_input, settled, queued_input = model.requests[1][0]
        self.assertEqual([first_input.content, queued_input.content], ["首轮输入", "排队输入"])
        self.assertEqual([(call.id, json.loads(call.result)) for call in settled.tool_calls],
                         [(END_RUN_CALL.id, {"status": "accepted"}), (CALL.id, {"error": "not_active"}),
                          (again.id, {"status": "accepted"})])

    async def test_end_run_with_only_whitespace_never_selects_delivery(self):
        class VoicePossible(Channel):
            selections = 0

            def select_delivery(self, reply):
                self.selections += 1
                reply.select_voice_delivery()
                return ReplyDelivery(self.deliver)

        model = ScriptModel(events(TextDelta(" \t"), ToolReady(END_RUN_CALL), TextDelta("\n\u3000")))
        channel = VoicePossible()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await self.idle(runtime)

        self.assertEqual((len(model.requests), channel.selections, channel.replies), (1, 0, []))
        outcome, = history.outcomes("main")
        self.assertEqual((outcome.model_status, outcome.delivery_status), ("complete", None))
        _, settled = history.read_after("main")
        self.assertEqual(settled.message.content, "")
        self.assertEqual(json.loads(settled.message.tool_calls[0].result), {"status": "accepted"})

    async def test_whitespace_only_delivery_depends_on_end_run_permission(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                model = ScriptModel(events(TextDelta(" \n")), events(ToolReady(END_RUN_CALL)))
                channel = Channel()
                tools = Tools([END_RUN_TOOL] if enabled else [])
                runtime, history = self.setup_runtime(model, channel, tools=tools)
                runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
                await self.idle(runtime)
                self.assertEqual([text for _, text in channel.replies], [] if enabled else [" \n"])
                self.assertEqual(len(model.requests), 2 if enabled else 1)
                self.assertEqual(history.outcomes("main")[0].delivery_status, None if enabled else DeliveryStatus.FULL)

    async def test_whitespace_prefix_streams_with_first_visible_text_and_keeps_voice_progress(self):
        handoffs = []
        first_chunk = "\n\t流式正文"
        full_text = first_chunk + "\n后续"

        class Voice(Channel):
            def select_delivery(self, reply):
                reply.select_voice_delivery()
                return ReplyDelivery(self.deliver)

            async def deliver(self, reply):
                first = await anext(reply)
                reply.report_progress(reply.info.reply_id, 2, first)
                handoffs.append((first, reply.progress))
                rest = "".join([chunk async for chunk in reply])
                self.replies.append((reply.info, first + rest))
                return Receipt(reply.info.reply_id, DeliveryStatus.FULL, first + rest)

        async def stream():
            yield ToolReady(END_RUN_CALL)
            yield TextDelta("\n")
            yield TextDelta("\t")
            self.assertEqual(handoffs, [])
            yield TextDelta("流式正文")
            # 首段必须已进入语音通道，且进度验证接收的是原始模型文本前缀。
            self.assertEqual(handoffs, [(first_chunk, (2, first_chunk))])
            yield TextDelta("\n后续")

        model = ScriptModel(stream)
        channel = Voice()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await self.idle(runtime)

        self.assertEqual([text for _, text in channel.replies], [full_text])
        _, settled = history.read_after("main")
        self.assertEqual(settled.message.content, full_text)
        self.assertEqual(json.loads(settled.message.tool_calls[0].result), {"status": "accepted"})

    async def test_text_and_end_run_settle_in_either_frame_order_without_buffering_or_follow_up(self):
        for end_first in (True, False):
            with self.subTest(end_first=end_first):
                streamed = asyncio.Event()

                class ObservingChannel:
                    async def deliver(self, reply):
                        self.text = ""
                        async for chunk in reply:
                            self.text += chunk
                            streamed.set()
                        return Receipt(reply.info.reply_id, DeliveryStatus.FULL, self.text)

                async def stream():
                    if end_first:
                        yield ToolReady(END_RUN_CALL)
                    yield TextDelta("流式正文")
                    await asyncio.wait_for(streamed.wait(), 1)
                    if not end_first:
                        yield ToolReady(END_RUN_CALL)

                channel = ObservingChannel()
                model = ScriptModel(stream)
                runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL]))
                runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
                await self.idle(runtime)
                self.assertEqual(channel.text, "流式正文")
                self.assertEqual(len(model.requests), 1)
                self.assertEqual(history.outcomes("main")[0].delivery_status, DeliveryStatus.FULL)
                _, settled = history.read_after("main")
                self.assertEqual(settled.message.content, "流式正文")
                self.assertEqual(json.loads(settled.message.tool_calls[0].result), {"status": "accepted"})

    async def test_text_empty_and_tools_continue_same_run_until_end_run(self):
        async def tool(args, context):
            return "普通工具结果"

        model = ScriptModel(events(TextDelta("进度正文")), events(), events(ToolReady(CALL)), events(),
                            events(TextDelta("最终正文"), ToolReady(END_RUN_CALL)))
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await self.idle(runtime)
        self.assertEqual([text for _, text in channel.replies], ["进度正文", "最终正文"])
        self.assertEqual(len(model.requests), 5)
        self.assertEqual(len({outcome.run_id for outcome in history.outcomes("main")}), 1)
        _, first_empty, _, second_empty, _ = history.outcomes("main")
        self.assertIsNone(first_empty.assistant_message_id)
        self.assertIsNone(second_empty.assistant_message_id)
        messages = [messages for messages, _, _ in model.requests]
        self.assertEqual(messages[0], [Message("user", "输入")])
        self.assertEqual(messages[1], [*messages[0], Message("assistant", "进度正文")])
        self.assertEqual(messages[2], messages[1])
        self.assertEqual(messages[3], [*messages[2], assistant_message("", (replace(CALL, result="普通工具结果"),))])
        self.assertEqual(messages[4], messages[3])

    async def test_unconfirmed_text_not_replayed_in_explicit_continuation(self):
        model = ScriptModel(events(TextDelta("未送达正文")), events(ToolReady(END_RUN_CALL)))
        channel = Channel(lambda info, text: Receipt(info.reply_id, DeliveryStatus.ZERO))
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await self.idle(runtime)
        first, second = history.outcomes("main")
        self.assertEqual(first.run_id, second.run_id)
        self.assertEqual(model.requests[1][0], model.requests[0][0])

    async def test_explicit_mode_still_obeys_round_limit(self):
        model = ScriptModel(events(TextDelta("进度正文")), events())
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL]),
                                              settings=RuntimeSettings(max_tool_rounds=2))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(runtime.last_failure, "tool_round_limit")
        first, second = history.outcomes("main")
        self.assertEqual(first.run_id, second.run_id)
        self.assertEqual([text for _, text in channel.replies], ["进度正文"])

    async def test_incomplete_voice_never_continues_explicit_mode(self):
        class Voice(Channel):
            async def deliver(self, reply):
                reply.select_voice_delivery()
                async for _ in reply:
                    pass
                return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, "已播")

        for calls_end in (False, True):
            with self.subTest(calls_end=calls_end):
                frames = [TextDelta("已播未播")]
                if calls_end:
                    frames.append(ToolReady(END_RUN_CALL))
                model = ScriptModel(events(*frames))
                runtime, history = self.setup_runtime(model, Voice(), tools=Tools([END_RUN_TOOL]))
                runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
                await asyncio.wait_for(runtime.wait_idle(), 2)
                self.assertEqual(runtime.last_failure, "voice_delivery_incomplete")
                self.assertEqual(len(model.requests), 1)
                outcome, = history.outcomes("main")
                self.assertEqual((outcome.model_status, outcome.delivery_status), ("complete", DeliveryStatus.PARTIAL))
                _, settled = history.read_after("main")
                self.assertEqual(settled.message.content, "已播")
                if calls_end:
                    result = json.loads(settled.message.tool_calls[0].result)
                    self.assertEqual(result, {"status": "ignored", "reason": "model_incomplete"})

    async def test_invalid_or_unregistered_end_run_does_not_end_run(self):
        for tools, arguments, error in (([], "{}", "unknown_tool"), ([END_RUN_TOOL], "[]", "invalid_arguments"),
                                        ([END_RUN_TOOL], '{"extra":null}', "invalid_arguments")):
            with self.subTest(arguments=arguments, error=error):
                call = replace(END_RUN_CALL, arguments=arguments)
                follow_up = [TextDelta("正常后续")]
                if tools:
                    follow_up.append(ToolReady(replace(END_RUN_CALL, id="valid-end")))
                model = ScriptModel(events(ToolReady(call)), events(*follow_up))
                channel = Channel()
                runtime, _ = self.setup_runtime(model, channel, tools=Tools(tools))
                runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
                await self.idle(runtime)
                self.assertEqual([text for _, text in channel.replies], ["正常后续"])
                settled, = model.requests[1][0][-1].tool_calls
                self.assertEqual(json.loads(settled.result), {"error": error})

    async def test_end_run_does_not_hide_model_failure(self):
        async def broken_stream():
            yield ToolReady(END_RUN_CALL)
            raise ModelError("truncated_stream")

        model = ScriptModel(broken_stream)
        runtime, history = self.setup_runtime(model, Channel(), tools=Tools([END_RUN_TOOL]))
        runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
        await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(runtime.last_failure, "model_failed")
        self.assertEqual(history.outcomes("main")[0].model_status, "model_failed")
        settled, = tool_calls(row.message for row in history.read_after("main"))
        self.assertEqual(json.loads(settled.result), {"status": "ignored", "reason": "model_incomplete"})

    async def test_end_run_does_not_hide_a_batch_result_write_failure(self):
        async def tool(args, context):
            return "写入失败的工具结果"

        model = ScriptModel(events(ToolReady(END_RUN_CALL), ToolReady(CALL)))
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([END_RUN_TOOL, Tool(SPEC, tool)]))
        persist = history.record_tool_result

        def fail_one_result(session_id, reply_id, call_id, result):
            if call_id == CALL.id:
                raise sqlite3.OperationalError("synthetic write failure")
            persist(session_id, reply_id, call_id, result)

        with patch.object(history, "record_tool_result", side_effect=fail_one_result):
            runtime.submit_messages([MessageDelivery(Message("user", "输入"), "trigger")])
            await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(runtime.last_failure, "runtime_failed")
        self.assertEqual((len(model.requests), channel.replies), (1, []))

    async def test_trigger_run_can_use_configured_tool_and_protects_summary_only_context(self):
        usage = []

        async def tool(args, context):
            self.assertEqual(runtime.active_run.run_id, context.run_id)
            self.assertEqual(runtime.active_run.completed_tool_rounds, 0)
            usage.append(context.call_id)
            return "工具结果"

        model = ScriptModel(events(ToolReady(CALL)), events(TextDelta("新回复")))
        runtime, history = self.setup_runtime(model, Channel(), tools=Tools([Tool(SPEC, tool)]))
        runtime.trigger_run()
        await self.idle(runtime)
        self.assertEqual(model.requests, [])
        (old_id,) = history.append("main", [Message("user", "已压缩的输入")])
        history.save_summary("main", Summary(old_id, "合成摘要"))
        runtime.trigger_run()
        await self.idle(runtime)
        self.assertIsNone(runtime.active_run)
        self.assertEqual(usage, [CALL.id])
        (first, _, _), (second, _, _) = model.requests
        self.assertEqual(first, [Message("compaction_summary", "合成摘要")])
        self.assertEqual([message.kind for message in second], ["compaction_summary", "assistant"])
        self.assertEqual([row.message.kind for row in history.tail("main", 10)],
                         ["user", "assistant", "assistant"])

    async def test_summary_only_trigger_with_empty_reply_can_continue(self):
        model = ScriptModel(events(), events(ToolReady(END_RUN_CALL)))
        runtime, history = self.setup_runtime(model, Channel(), tools=Tools([END_RUN_TOOL]))
        (old_id,) = history.append("main", [Message("user", "已压缩的输入")])
        history.save_summary("main", Summary(old_id, "合成摘要"))
        runtime.trigger_run()
        await self.idle(runtime)
        first, second = history.outcomes("main")
        self.assertEqual(first.run_id, second.run_id)
        self.assertIsNone(first.assistant_message_id)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual([messages for messages, _, _ in model.requests],
                         [[Message("compaction_summary", "合成摘要")]] * 2)

    async def test_real_pending_input_replaces_or_prevents_trigger(self):
        for before_trigger in (False, True):
            with self.subTest(before_trigger=before_trigger):
                model = ScriptModel(events(TextDelta("仅真实输入的回复")))
                runtime, history = self.setup_runtime(model, Channel())
                message = Message("user", "真正输入")
                history.append("main", [Message("assistant", "已有历史")])
                if before_trigger:
                    runtime.submit_messages((MessageDelivery(message, "trigger"),))
                runtime.trigger_run()
                if not before_trigger:
                    runtime.submit_messages((MessageDelivery(message, "trigger"),))
                await self.idle(runtime)
                self.assertEqual(len(model.requests), 1)
                self.assertEqual(model.requests[0][0][-1], message)

    async def test_real_input_wins_during_trigger_run_record_lock_retry(self):
        model, channel = ScriptModel(events(TextDelta("真实输入的回复"))), Channel()
        self.addCleanup((history := History(":memory:")).close)
        agent = history.ensure_main_agent("main")
        runtime = Runtime("main", history, model, channel, agent=agent, retry_sqlite_locks=True)
        self.addAsyncCleanup(runtime.close)
        history.append("main", [Message("assistant", "已有历史")])
        attempted = asyncio.Event()
        failed_run_ids = []

        def locked(agent_id, run_id, *, can_start):
            failed_run_ids.append(run_id)
            attempted.set()
            error = sqlite3.OperationalError("synthetic lock")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error

        with patch.object(history, "start_agent_run", side_effect=locked):
            runtime.trigger_run()
            await asyncio.wait_for(attempted.wait(), 2)
            self.assertIsNone(runtime.active_run)
            real = Message("user", "在重试期间到达")
            runtime.submit_messages((MessageDelivery(real, "trigger"),))
            await self.idle(runtime)
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0][0][-1], real)
        (skipped,) = failed_run_ids
        self.assertIsNone(history.agent_run(skipped))
        ((info, _),) = channel.replies
        self.assertEqual(history.agent_run(info.run_id).status, "completed")

    async def test_empty_wake_rechecks_binding_and_real_input_after_context_assembly(self):
        for incoming in (False, True):
            with self.subTest(incoming=incoming):
                workspace = image_workspace(self)
                picture = save_image(workspace, PNG_BYTES)
                model = ScriptModel(events(TextDelta("真实输入回复")))
                history = History(":memory:")
                self.addCleanup(history.close)
                agent = history.ensure_main_agent("main")
                history.append("main", [Message("user", (picture,))])
                runtime = Runtime("main", history, model, Channel(), agent=agent, workspace=workspace)
                self.addAsyncCleanup(runtime.close)
                assembling, release = asyncio.Event(), asyncio.Event()
                call_binding = original_call = object()
                assemble = PreparedContext.assemble

                async def pause_assembly(context, workspace):
                    if not assembling.is_set():
                        assembling.set()
                        await release.wait()
                    return await assemble(context, workspace)

                with (patch.object(PreparedContext, "assemble", pause_assembly),
                      patch("agent_companion.images._read_image") as read,
                      self.assertLogs("agent_companion.runtime.engine", level="DEBUG") as logs):
                    runtime.trigger_run(lambda: call_binding is original_call)
                    try:
                        await asyncio.wait_for(assembling.wait(), 2)
                        pending_run, = history._db.execute("SELECT run_id FROM agent_runs").fetchone()
                        real = Message("user", "真正输入")
                        if incoming:
                            runtime.submit_messages((MessageDelivery(real, "trigger"),))
                        else:
                            call_binding = object()
                    finally:
                        release.set()
                    await self.idle(runtime)
                self.assertEqual(history.agent_run(pending_run).status, "completed")
                self.assertEqual(len(history.outcomes("main")), int(incoming))
                self.assertEqual(len(model.requests), int(incoming))
                self.assertEqual(sum("model request started" in line for line in logs.output), int(incoming))
                read.assert_not_called()
                if incoming:
                    self.assertEqual(model.requests[0][0][-1], real)
                    self.assertEqual(model.requests[0][0][0].parts, (Text(f"图片路径：\n{picture.url}"),))

    async def test_reentrant_trigger_guard_does_not_steal_queued_input(self):
        model = ScriptModel(events(TextDelta("处理真实输入")))
        runtime, history = self.setup_runtime(model, Channel())
        history.append("main", [Message("assistant", "已有历史")])
        real = Message("user", "检查通话时同步交接")

        def handoff():
            runtime.submit_messages((MessageDelivery(real, "trigger"),))
            return True

        runtime.trigger_run(handoff)
        await self.idle(runtime)
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0][0][-1], real)

    async def test_failed_reply_commit_discards_queued_and_late_wake_without_blocking_real_input(self):
        model = ScriptModel(events(TextDelta("没有可靠结算")), events(TextDelta("真实输入的回复")))
        runtime, history = self.setup_runtime(model, Channel())
        original = Message("user", "最初输入")

        def fail_commit(outcome, rows, **kwargs):
            runtime.trigger_run()
            self.assertIsNotNone(runtime._trigger)
            raise RuntimeError("synthetic reply commit failure")

        with patch.object(history, "finalize_reply", side_effect=fail_commit):
            runtime.submit_messages((MessageDelivery(original, "trigger"),))
            await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(runtime.last_failure, "runtime_failed")
        self.assertEqual(history.outcomes("main"), [])
        self.assertEqual(len(model.requests), 1)
        runtime.trigger_run()  # ASR 也可能晚于失败的回执写入。
        await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(len(model.requests), 1)
        real = Message("user", "下一个实际输入")
        runtime.submit_messages((MessageDelivery(real, "trigger"),))
        await self.idle(runtime)
        self.assertEqual([request[0] for request in model.requests], [[original], [original, real]])
        self.assertEqual(len(history.outcomes("main")), 1)

    async def test_close_cancels_active_and_queued_tools_before_waiting_for_child_model(self):
        model_closing, model_release, model_stopped = (asyncio.Event() for _ in range(3))
        tool_active, tool_closing, tool_release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        queued_started, queued_closing = asyncio.Event(), asyncio.Event()
        lock = asyncio.Lock()

        class Model:
            async def stream(self, messages, tools, *, thinking, instructions=None):
                try:
                    yield ToolReady(CALL)
                    yield ToolReady(ToolCall("queued", SPEC.name, "{}"))
                    await asyncio.Future()
                finally:
                    model_closing.set()
                    await model_release.wait()
                    model_stopped.set()

        async def tool(args, context):
            if context.call_id == "queued":
                queued_started.set()
                try:
                    async with lock:
                        self.fail("queued tool executed after shutdown")
                finally:
                    queued_closing.set()
            async with lock:
                tool_active.set()
                try:
                    await asyncio.Future()
                finally:
                    tool_closing.set()
                    await tool_release.wait()

        runtime, _ = self.setup_runtime(Model(), None, tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages((MessageDelivery(Message("user", "synthetic"), "trigger"),))
        await asyncio.wait_for(tool_active.wait(), 2)
        await asyncio.wait_for(queued_started.wait(), 2)
        first = asyncio.create_task(runtime.close())
        second = None
        try:
            await asyncio.wait_for(model_closing.wait(), 2)
            await asyncio.wait_for(tool_closing.wait(), 2)
            await asyncio.wait_for(queued_closing.wait(), 2)
            second = asyncio.create_task(runtime.close())
            first.cancel()
            await asyncio.sleep(0)
            first.cancel()
            self.assertFalse(runtime.idle)
            model_release.set()
            await asyncio.wait_for(model_stopped.wait(), 2)
            await asyncio.sleep(0)
            self.assertFalse(runtime.idle)
            self.assertFalse(first.done())
            self.assertFalse(second.done())
            tool_release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(first, 2)
            await asyncio.wait_for(second, 2)
            self.assertTrue(runtime.idle)
        finally:
            tool_release.set()
            model_release.set()
            await asyncio.gather(*(task for task in (first, second) if task is not None), return_exceptions=True)

    async def test_mixed_receipt_and_tool_complete_in_both_orders(self):
        for first in ("tool", "receipt"):
            with self.subTest(first=first):
                tool_started, tool_release, tool_sent = (asyncio.Event() for _ in range(3))
                receipt_started, receipt_release, receipt_sent = (asyncio.Event() for _ in range(3))
                model_release = asyncio.Event()

                async def mixed():
                    yield TextDelta("first")
                    yield ToolReady(CALL)
                    await model_release.wait()
                    yield TextDelta(" more")

                async def tool(args, context):
                    self.assertEqual((args, context.session_id, context.call_id), ({}, "main", CALL.id))
                    tool_started.set()
                    await tool_release.wait()
                    tool_sent.set()
                    return "tool says done"

                class GatedChannel(Channel):
                    async def deliver(self, reply):
                        if len(self.replies):
                            return await super().deliver(reply)
                        prefix = await anext(reply)
                        self.replies.append((reply.info, prefix))
                        receipt_started.set()
                        await receipt_release.wait()
                        receipt_sent.set()
                        return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, prefix)

                model = ScriptModel(mixed, events(TextDelta("second")))
                channel = GatedChannel()
                runtime, history = self.setup_runtime(model, channel, tools=Tools([Tool(SPEC, tool)]))
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                await asyncio.wait_for(asyncio.gather(tool_started.wait(), receipt_started.wait()), 2)
                runtime.submit_messages((MessageDelivery(Message("user", "two"), "trigger"),
                                         MessageDelivery(Message("user", "three"), "trigger")))
                if first == "tool":
                    tool_release.set()
                    await tool_sent.wait()
                    self.assertFalse(receipt_sent.is_set())
                    model_release.set()
                else:
                    receipt_release.set()
                    await receipt_sent.wait()
                    self.assertFalse(tool_sent.is_set())
                    model_release.set()
                self.assertEqual(len(model.requests), 1)
                _, snapshot = history.context_snapshot("main")
                self.assertEqual([row.message.content for row in snapshot], ["one", ""])
                self.assertTrue(snapshot[-1].active_reply)
                staged_id = snapshot[-1].message_id
                self.assertEqual(snapshot[-1].message.tool_calls[0].result,
                                 "tool says done" if first == "tool" else None)
                if first == "tool":
                    receipt_release.set()
                else:
                    tool_release.set()
                await self.idle(runtime)
                self.assertEqual(len(model.requests), 2)
                self.assertEqual(history.read_after("main")[1].message_id, staged_id)
                self.assertEqual([item.content for item in model.requests[1][0]],
                                 ["one", "first", "two", "three"])
                self.assertEqual(channel.replies[0][0].run_id, channel.replies[1][0].run_id)
                self.assertNotEqual(channel.replies[0][0].reply_id, channel.replies[1][0].reply_id)

    async def test_full_voice_receipt_does_not_stop_active_model(self):
        stop, receipt_done, tool_done = (asyncio.Event() for _ in range(3))

        async def mixed():
            yield TextDelta("already confirmed")
            yield ToolReady(CALL)
            await stop.wait()

        async def tool(args, context):
            tool_done.set()
            return "done"

        class EarlyChannel(Channel):
            async def deliver(self, reply):
                reply.select_voice_delivery()
                text = await anext(reply)
                receipt_done.set()
                return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)

        model = ScriptModel(mixed, events())
        runtime, history = self.setup_runtime(model, EarlyChannel(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await asyncio.wait_for(asyncio.gather(tool_done.wait(), receipt_done.wait()), 2)
        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(history.outcomes("main"), [])
        stop.set()
        await self.idle(runtime)
        self.assertEqual(len(model.requests), 2)

    async def test_voice_transcript_preempts_before_first_frame(self):
        for racing_tool_frame, explicit_end in ((False, False), (True, False), (True, True)):
            with self.subTest(racing_tool_frame=racing_tool_frame, explicit_end=explicit_end):
                requested, release_frame = asyncio.Event(), asyncio.Event()
                first, second = (MessageDelivery(Message("user", text), "trigger", voice_transcript=True)
                                 for text in ("第一段话", "还有"))
                executed = []

                async def old_reply():
                    requested.set()
                    await release_frame.wait()
                    yield ToolReady(CALL)
                    yield TextDelta("过期正文")

                async def tool(args, context):
                    executed.append(context.call_id)
                    return "旧工具结果"

                frames = [TextDelta("合并后的回复")]
                tools = [Tool(SPEC, tool)]
                settled = Message("assistant", "合并后的回复")
                if explicit_end:
                    tools.append(END_RUN_TOOL)
                    frames.append(ToolReady(END_RUN_CALL))
                    settled = assistant_message("合并后的回复", (replace(END_RUN_CALL, result='{"status":"accepted"}'),))
                model, channel = ScriptModel(old_reply, events(*frames)), Channel()
                history = History(":memory:")
                self.addCleanup(history.close)
                agent = history.ensure_main_agent("main")
                runtime = Runtime(agent.session_id, history, model, channel, tools=Tools(tools), agent=agent)
                self.addAsyncCleanup(runtime.close)
                scheduler = SessionScheduler()
                scheduler.bind(runtime.submit_messages)

                def stop():
                    pass

                scheduler.call_started(stop)
                scheduler.call_input(stop, (first,), input_active=False)
                await asyncio.wait_for(requested.wait(), 2)
                scheduler.call_input(stop, (), input_active=True)
                scheduler.call_input(stop, (second,), input_active=None)
                self.assertFalse(runtime.has_pending_messages)
                if racing_tool_frame:
                    release_frame.set()  # 先让旧帧就绪，但在 reader 恢复前完成入队。
                scheduler.call_input(stop, (), input_active=False)

                await self.idle(runtime)
                self.assertEqual(executed, [])
                self.assertEqual([text for _, text in channel.replies], ["合并后的回复"])
                self.assertEqual([request[0] for request in model.requests],
                                 [[first.message], [first.message, second.message]])
                interrupted, resumed = history.outcomes("main")
                self.assertEqual(interrupted.model_status, "model_interrupted")
                self.assertNotEqual(interrupted.run_id, resumed.run_id)
                old_run = history.agent_run(interrupted.run_id)
                expected = ("failed", "model_interrupted") if explicit_end else ("completed", None)
                self.assertEqual((old_run.status, old_run.error), expected)
                new_run = history.agent_run(resumed.run_id)
                self.assertEqual((new_run.status, new_run.result, new_run.error), ("completed", "合并后的回复", None))
                self.assertEqual([row.message for row in history.read_after("main")],
                                 [first.message, second.message, settled])

    async def test_voice_restart_includes_transcript_arriving_during_write_lock_retry(self):
        for via_receipt in (False, True):
            with self.subTest(via_receipt=via_receipt):
                await self._check_voice_restart_during_write_lock(via_receipt=via_receipt)

    async def _check_voice_restart_during_write_lock(self, *, via_receipt):
        requested, release_frame, write_blocked = (asyncio.Event() for _ in range(3))
        stop_playback = asyncio.Event()
        first = MessageDelivery(Message("user", "A"), "trigger", voice_transcript=True)
        second = MessageDelivery(Message("user", "T" if via_receipt else "B"), "trigger",
                                 voice_transcript=not via_receipt)
        third = MessageDelivery(Message("user", "B" if via_receipt else "C"), "trigger", voice_transcript=True)
        executed, attempts = [], []

        class Voice(Channel):
            async def deliver(self, reply):
                if via_receipt and not self.replies:
                    reply.select_voice_delivery()
                    self.replies.append((reply.info, await anext(reply)))
                    await stop_playback.wait()
                    return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, "已播")
                return await super().deliver(reply)

        async def old_reply():
            if via_receipt:
                yield TextDelta("已播，剩下未播")
            requested.set()
            await release_frame.wait()
            yield TextDelta("过期回复")

        async def restarted_reply():
            if model.requests[-1][0][-1] == second.message:
                yield ToolReady(CALL)  # 只有遗漏后续转写的请求才会执行工具。
            else:
                yield TextDelta("新回复")

        async def tool(args, context):
            executed.append(context.call_id)
            return "工具结果"

        model = ScriptModel(old_reply, restarted_reply, events(TextDelta("新回复")))
        runtime, history = self.setup_runtime(model, Voice(), tools=Tools([Tool(SPEC, tool)]),
                                              retry_sqlite_locks=True)
        append = history.append

        def append_with_busy(session_id, messages, **kwargs):
            messages = tuple(messages)
            attempts.append(messages)
            if not write_blocked.is_set():
                write_blocked.set()
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise error
            return append(session_id, messages, **kwargs)

        runtime.submit_messages((first,))
        await asyncio.wait_for(requested.wait(), 2)
        with patch.object(history, "append", side_effect=append_with_busy):
            runtime.submit_messages((second,))
            if via_receipt:
                stop_playback.set()  # T 先入队，由停播回执打断旧模型。
            await asyncio.wait_for(write_blocked.wait(), 2)
            runtime.submit_messages((third,))
            await self.idle(runtime)

        expected = [first.message]
        if via_receipt:
            expected.append(Message("assistant", "已播"))
        expected.extend((second.message, third.message))
        self.assertEqual([request[0] for request in model.requests],
                         [[first.message], expected])
        self.assertEqual(executed, [])
        self.assertEqual(attempts, [(second.message,), (second.message, third.message)])
        self.assertEqual([row.message for row in history.read_after("main")],
                         [*expected, Message("assistant", "新回复")])

    async def test_voice_transcripts_wait_for_started_tool_then_generate_once(self):
        for terminal in ("streaming", "zero_receipt", "partial_receipt", "eof", "closing"):
            with self.subTest(terminal=terminal):
                tool_started, release_tool = asyncio.Event(), asyncio.Event()
                model_stopped, release_model = asyncio.Event(), asyncio.Event()
                close_started, close_finished = asyncio.Event(), asyncio.Event()
                stop_playback = asyncio.Event()
                receipt_status = {"zero_receipt": DeliveryStatus.ZERO,
                                  "partial_receipt": DeliveryStatus.PARTIAL}.get(terminal)
                confirmed = "已经播出" if receipt_status == DeliveryStatus.PARTIAL else ""
                first, second, third = (MessageDelivery(Message("user", text), "trigger", voice_transcript=True)
                                        for text in ("第一段话", "还有", "最后一句"))
                requests, executed = [], []

                class Voice(Channel):
                    async def deliver(self, reply):
                        if not self.replies and receipt_status is not None:
                            reply.select_voice_delivery()
                            self.replies.append((reply.info, await anext(reply)))
                            await stop_playback.wait()
                            return Receipt(reply.info.reply_id, receipt_status, confirmed)
                        return await super().deliver(reply)

                class Model:
                    async def stream(self, messages, tools, *, thinking, instructions=None):
                        requests.append(list(messages))
                        if len(requests) > 1:
                            yield TextDelta("新的回复")
                            return
                        if receipt_status is not None:
                            yield TextDelta("已经播出，剩下未播")
                        yield ToolReady(CALL)
                        if terminal == "streaming" or receipt_status is not None:
                            try:
                                await release_model.wait()
                            finally:
                                model_stopped.set()
                        elif terminal == "closing":
                            try:
                                yield ModelClosing(complete=True)
                            finally:
                                close_started.set()
                                await release_model.wait()
                                close_finished.set()

                async def tool(args, context):
                    executed.append(context.call_id)
                    tool_started.set()
                    await release_tool.wait()
                    return "工具结果"

                runtime, history = self.setup_runtime(Model(), Voice(), tools=Tools([Tool(SPEC, tool)]))
                runtime.submit_messages((first,))
                await asyncio.wait_for(tool_started.wait(), 2)
                if terminal == "closing":
                    await asyncio.wait_for(close_started.wait(), 2)
                if receipt_status is not None:
                    stop_playback.set()
                    await asyncio.wait_for(model_stopped.wait(), 2)
                runtime.submit_messages((second,))
                if terminal == "streaming":
                    await asyncio.wait_for(model_stopped.wait(), 2)
                runtime.submit_messages((third,))
                self.assertEqual(requests, [[first.message]])
                self.assertFalse(any(row.message in (second.message, third.message) for row in history.read_after("main")))

                if terminal == "closing":
                    release_model.set()
                release_tool.set()
                await self.idle(runtime)
                if terminal == "closing":
                    self.assertTrue(close_finished.is_set())
                self.assertEqual(executed, [CALL.id])
                outcome = history.outcomes("main")[0]
                self.assertEqual(outcome.model_status,
                                 "complete" if terminal in ("eof", "closing") else "model_interrupted")
                self.assertEqual(outcome.delivery_status, receipt_status)
                combined = [first.message, assistant_message(confirmed, (replace(CALL, result="工具结果"),)),
                            second.message, third.message]
                self.assertEqual(requests, [[first.message], combined])
                self.assertEqual([row.message for row in history.read_after("main")],
                                 [*combined, Message("assistant", "新的回复")])

    async def test_voice_receipt_stops_blocked_model_but_settles_started_tool_and_next_run(self):
        for status, confirmed in ((DeliveryStatus.PARTIAL, "first"), (DeliveryStatus.ZERO, "")):
            with self.subTest(status=status):
                receipt_ready, model_cancelled, model_closed, release_model = (asyncio.Event() for _ in range(4))
                tool_started, release_tool = asyncio.Event(), asyncio.Event()
                requests, ran_calls = [], []
                late_call = ToolCall("late", SPEC.name, "{}")

                class Model:
                    async def stream(self, messages, tools, *, thinking, instructions=None):
                        requests.append(list(messages))
                        if len(requests) > 1:
                            yield TextDelta("next")
                            return
                        try:
                            yield TextDelta("first unconfirmed")
                            yield ToolReady(CALL)
                            try:
                                await asyncio.Future()
                            except asyncio.CancelledError:
                                model_cancelled.set()
                                await release_model.wait()
                                yield ToolReady(late_call)
                        finally:
                            model_closed.set()

                class Voice(Channel):
                    async def deliver(self, reply):
                        reply.select_voice_delivery()
                        if self.replies:
                            return await super().deliver(reply)
                        self.replies.append((reply.info, await anext(reply)))
                        await receipt_ready.wait()
                        return Receipt(reply.info.reply_id, status, confirmed)

                async def tool(args, context):
                    ran_calls.append(context.call_id)
                    tool_started.set()
                    await release_tool.wait()
                    return "tool result"

                voice = Voice()
                runtime, history = self.setup_runtime(Model(), voice, tools=Tools([Tool(SPEC, tool)]))
                try:
                    runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                    await asyncio.wait_for(tool_started.wait(), 2)
                    runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
                    receipt_ready.set()
                    await asyncio.wait_for(model_cancelled.wait(), 2)
                    runtime.submit_messages([MessageDelivery(Message("user", "three"), "trigger")])
                    self.assertEqual(history.outcomes("main"), [])
                    self.assertEqual(len(requests), 1)
                    release_tool.set()
                    await self.idle(runtime)
                    self.assertFalse(model_closed.is_set())
                    self.assertEqual(requests[1], [Message("user", "one"), assistant_message(confirmed, (replace(CALL, result="tool result"),)),
                                                  Message("user", "two")])
                    # 单有停播回执不合并普通输入。
                    self.assertEqual(requests[2], [*requests[1], Message("assistant", "next"), Message("user", "three")])
                    first, second, third = history.outcomes("main")
                    self.assertEqual((first.model_status, first.delivery_status), ("model_interrupted", status))
                    self.assertNotEqual(first.run_id, second.run_id)
                    self.assertNotEqual(second.run_id, third.run_id)
                    release_model.set()
                    await asyncio.wait_for(model_closed.wait(), 2)
                    self.assertEqual(ran_calls, [CALL.id])
                finally:
                    release_model.set()

    async def test_cancelled_model_child_leaves_voice_settlement_and_queue_running(self):
        for order in ("simultaneous", "model first", "ordinary full"):
            with self.subTest(order=order):
                release_model, model_exiting, release_receipt = (asyncio.Event() for _ in range(3))
                tool_started, release_tool = asyncio.Event(), asyncio.Event()
                recorded = []

                async def script():
                    yield TextDelta("confirmed tail")
                    yield ToolReady(CALL)
                    await release_model.wait()
                    model_exiting.set()
                    raise asyncio.CancelledError

                class ChannelForTest(Channel):
                    async def deliver(self, reply):
                        if self.replies:
                            return await super().deliver(reply)
                        if order != "ordinary full":
                            reply.select_voice_delivery()
                        text = await anext(reply)
                        self.replies.append((reply.info, text))
                        await release_receipt.wait()
                        if order == "simultaneous":
                            release_model.set()  # 子任务先于等待者醒来，与有效回执一同就绪。
                        if order == "ordinary full":
                            return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)
                        return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, "confirmed")

                async def tool(args, context):
                    tool_started.set()
                    await release_tool.wait()
                    recorded.append(context.call_id)
                    return "result"

                model = ScriptModel(script, events(TextDelta("next")))
                runtime, history = self.setup_runtime(model, ChannelForTest(), tools=Tools([Tool(SPEC, tool)]))
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                await asyncio.wait_for(tool_started.wait(), 2)
                runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
                if order != "simultaneous":
                    release_model.set()
                    await asyncio.wait_for(model_exiting.wait(), 2)
                release_receipt.set()
                await asyncio.wait_for(model_exiting.wait(), 2)
                self.assertEqual(history.outcomes("main"), [])
                release_tool.set()
                await self.idle(runtime)
                first, second = history.outcomes("main")
                self.assertNotEqual(first.run_id, second.run_id)
                self.assertEqual(recorded, [CALL.id])
                if order == "ordinary full":
                    self.assertEqual((first.model_status, first.delivery_status),
                                     ("model_cancelled", DeliveryStatus.FULL))
                    prefix = "confirmed tail"
                else:
                    self.assertEqual((first.model_status, first.delivery_status),
                                     ("model_interrupted", DeliveryStatus.PARTIAL))
                    prefix = "confirmed"
                self.assertEqual(model.requests[1][0], [Message("user", "one"), assistant_message(prefix, (replace(CALL, result="result"),)),
                                                      Message("user", "two")])

    async def test_stuck_model_cleanup_pauses_at_limit_and_shutdown_does_not_cancel_again(self):
        releases = [asyncio.Event(), asyncio.Event()]
        cleaned = [asyncio.Event(), asyncio.Event()]
        cancellations = [0, 0]

        def stuck(index):
            async def script():
                yield TextDelta("interrupted")
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancellations[index] += 1
                    try:
                        await releases[index].wait()
                    except asyncio.CancelledError:
                        cancellations[index] += 1
                        raise
                finally:
                    cleaned[index].set()
            return script

        class Voice(Channel):
            async def deliver(self, reply):
                reply.select_voice_delivery()
                if len(self.replies) == 2:
                    return await super().deliver(reply)
                self.replies.append((reply.info, await anext(reply)))
                return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)

        model = ScriptModel(stuck(0), stuck(1), events(TextDelta("last response")))
        runtime, history = self.setup_runtime(model, Voice())
        try:
            with self.assertLogs("agent_companion.runtime.engine", level="WARNING") as reached:
                for text in ("one", "two"):
                    runtime.submit_messages([MessageDelivery(Message("user", text), "trigger")])
                runtime.submit_messages((MessageDelivery(Message("user", "deferred record"), "record"),))
                runtime.submit_messages((MessageDelivery(Message("user", "three"), "trigger"),))
                await asyncio.wait_for(runtime.wait_idle(), 2)
            self.assertEqual(len(model.requests), 2)
            self.assertEqual(runtime.last_failure, "model_cleanup_blocked")
            self.assertTrue(any("capacity reached; pending=2" in row for row in reached.output))
            self.assertEqual([r.message.content for r in history.read_after("main")], ["one", "two"])
            self.assertTrue(runtime.has_pending_messages)

            releases[0].set()
            async with asyncio.timeout(2):
                while len(history.outcomes("main")) != 3:
                    await asyncio.sleep(0)
            await self.idle(runtime)
            self.assertEqual([r.message.content for r in history.read_after("main")],
                             ["one", "two", "deferred record", "three", "last response"])
            self.assertIn(Message("user", "deferred record"), model.requests[-1][0])
            with patch("agent_companion.runtime.engine._MODEL_CLOSE_GRACE", .01):
                with self.assertLogs("agent_companion.runtime.engine", level="WARNING") as closing:
                    await asyncio.wait_for(runtime.close(), 2)
            self.assertTrue(any("still running after shutdown grace; pending=1" in row for row in closing.output))
            self.assertFalse(cleaned[1].is_set())
            self.assertEqual(cancellations, [1, 1])
        finally:
            for release in releases:
                release.set()
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in cleaned)), 2)

    async def test_tool_continuation_waits_for_capacity_without_restarting_the_run(self):
        for shutdown in (False, True):
            with self.subTest(shutdown=shutdown):
                await self._check_tool_continuation_at_capacity(shutdown=shutdown)

    async def _check_tool_continuation_at_capacity(self, *, shutdown):
        cleanup_started, release_cleanup, cleanup_finished = (asyncio.Event() for _ in range(3))
        tool_started, release_tool = asyncio.Event(), asyncio.Event()
        cancellations = []
        calls = []

        async def interrupted():
            yield TextDelta("old")
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancellations.append("reader")
                cleanup_started.set()
                try:
                    await release_cleanup.wait()
                except asyncio.CancelledError:
                    cancellations.append("cleanup")
                    raise
                finally:
                    cleanup_finished.set()

        async def tool(args, context):
            calls.append(context.call_id)
            tool_started.set()
            await release_tool.wait()
            return "result"

        class Voice(Channel):
            async def deliver(self, reply):
                reply.select_voice_delivery()
                if self.replies:
                    return await super().deliver(reply)
                self.replies.append((reply.info, await anext(reply)))
                return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)

        model = ScriptModel(interrupted, events(TextDelta("tool round"), ToolReady(CALL)),
                            events(TextDelta("final answer")))
        voice = Voice()
        runtime, history = self.setup_runtime(model, voice, tools=Tools([Tool(SPEC, tool)]))
        try:
            runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
            runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
            await asyncio.wait_for(asyncio.gather(tool_started.wait(), cleanup_started.wait()), 2)
            # 模拟执行中的工具链遇到容量紧缩；正常完成的应答本身不占退役名额。
            with patch("agent_companion.runtime.engine._MAX_RETIRED_MODELS", 1):
                with self.assertLogs("agent_companion.runtime.engine", level="WARNING") as blocked:
                    release_tool.set()
                    async with asyncio.timeout(2):
                        while runtime.last_failure != "model_cleanup_blocked":
                            await asyncio.sleep(0)
                self.assertTrue(any("capacity reached; pending=1" in row for row in blocked.output))
                self.assertEqual(len(model.requests), 2)
                rows = [row.message for row in history.read_after("main")]
                self.assertEqual(rows[-1].tool_calls, (replace(CALL, result="result"),))
                if shutdown:
                    worker = runtime._worker
                    with (patch("agent_companion.runtime.engine._MODEL_CLOSE_GRACE", .01),
                          self.assertLogs("agent_companion.runtime.engine", level="WARNING") as closing):
                        await asyncio.wait_for(runtime.close(), 2)
                    self.assertTrue(worker.cancelled())
                    self.assertTrue(any("still running after shutdown grace" in row for row in closing.output))
                    self.assertFalse(cleanup_finished.is_set())
                release_cleanup.set()
                await asyncio.wait_for(cleanup_finished.wait(), 2)
                if not shutdown:
                    await self.idle(runtime)
            self.assertEqual(cancellations, ["reader"])
            self.assertEqual(calls, [CALL.id])
            outcomes = history.outcomes("main")
            if shutdown:
                self.assertEqual(len(model.requests), 2)
                self.assertEqual(len(outcomes), 2)
                self.assertEqual([row.message for row in history.read_after("main")], rows)
            else:
                old, tool_round, final = outcomes
                self.assertNotEqual(old.run_id, tool_round.run_id)
                self.assertEqual(tool_round.run_id, final.run_id)
                self.assertEqual(voice.replies[-1][1], "final answer")
        finally:
            release_tool.set()
            release_cleanup.set()

    async def test_voice_receipt_wins_over_simultaneous_tool_frame(self):
        ready = asyncio.Event()

        async def script():
            yield TextDelta("not played")
            await ready.wait()
            yield ToolReady(CALL)

        class Voice:
            async def deliver(self, reply):
                reply.select_voice_delivery()
                await anext(reply)
                # 模型帧会先于等待投递任务的 Runtime 唤醒，但此时回执已返回。
                ready.set()
                return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)

        ran_tool = asyncio.Event()

        async def tool(args, context):
            ran_tool.set()
            return "unexpected"

        model = ScriptModel(script)
        runtime, history = self.setup_runtime(model, Voice(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await self.idle(runtime)
        self.assertFalse(ran_tool.is_set())
        self.assertEqual([entry.message for entry in history.read_after("main")], [Message("user", "one")])
        self.assertEqual(len(model.requests), 1)
        outcome, = history.outcomes("main")
        self.assertEqual((outcome.model_status, outcome.delivery_status, outcome.assistant_message_id),
                         ("model_interrupted", DeliveryStatus.ZERO, None))

    async def test_voice_receipt_after_model_completion_still_blocks_tool_continuation(self):
        model_finished, release_receipt = asyncio.Event(), asyncio.Event()
        replay = PrivateData(bytes(16), b"opaque tool replay")

        async def script():
            yield TextDelta("first unconfirmed")
            yield ToolReady(CALL)
            yield AssistantPartsReady((Reasoning(replay),))
            model_finished.set()

        class Voice(Channel):
            async def deliver(self, reply):
                reply.select_voice_delivery()
                text = "".join([part async for part in reply])
                self.replies.append((reply.info, text))
                if len(self.replies) == 1:
                    await release_receipt.wait()
                    return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, "first")
                return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)

        async def tool(args, context):
            return "tool result"

        model = ScriptModel(script, events(TextDelta("next")), events(TextDelta("another")))
        runtime, history = self.setup_runtime(model, Voice(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await asyncio.wait_for(model_finished.wait(), 2)
        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger", voice_transcript=True)])
        runtime.submit_messages([MessageDelivery(Message("user", "three"), "trigger", voice_transcript=True)])
        release_receipt.set()
        await self.idle(runtime)
        first, second, third = history.outcomes("main")
        self.assertEqual((first.model_status, first.delivery_status), ("complete", DeliveryStatus.PARTIAL))
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertNotEqual(second.run_id, third.run_id)
        self.assertEqual(model.requests[1][0], [Message("user", "one"), assistant_message("first", (replace(CALL, result="tool result"),), reasoning=replay),
                                                Message("user", "two")])
        self.assertEqual(model.requests[2][0], [*model.requests[1][0], Message("assistant", "next"), Message("user", "three")])

    async def test_voice_interruption_blocks_queued_serial_tool(self):
        for model_complete in (False, True):
            with self.subTest(model_complete=model_complete):
                started, release = asyncio.Event(), asyncio.Event()
                queued = ToolCall("queued", SPEC.name, "{}")
                invocations = []

                async def script():
                    yield TextDelta("first unconfirmed")
                    yield ToolReady(CALL)
                    yield ToolReady(queued)
                    if not model_complete:
                        await asyncio.Future()

                async def tool(args, context):
                    invocations.append(context.call_id)
                    if context.call_id == CALL.id:
                        started.set()
                        await release.wait()
                    return "tool result"

                class Voice:
                    async def deliver(self, reply):
                        reply.select_voice_delivery()
                        await anext(reply)
                        await started.wait()
                        # 锁释放与回执汇合竞争：等待者不能依赖 worker 已先结算回执。
                        release.set()
                        return Receipt(reply.info.reply_id, DeliveryStatus.PARTIAL, "first")

                model = ScriptModel(script)
                runtime, history = self.setup_runtime(model, Voice(), tools=Tools([Tool(SPEC, tool, serial_per_request=True)]))
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                await self.idle(runtime)
                self.assertEqual(invocations, [CALL.id])
                self.assertEqual(len(model.requests), 1)
                self.assertEqual(history.read_after("main")[-1].message.tool_calls, (
                    replace(CALL, result="tool result"), replace(queued, result='{"error":"tool_cancelled"}'),
                ))
                outcome, = history.outcomes("main")
                self.assertEqual(outcome.model_status, "complete" if model_complete else "model_interrupted")

    async def test_runtime_shutdown_blocks_queued_serial_tool_at_lock_handoff(self):
        for close_now in (False, True):
            with self.subTest(close_now=close_now):
                started, release = asyncio.Event(), asyncio.Event()
                queued = ToolCall("queued", SPEC.name, "{}")
                queued_result = asyncio.get_running_loop().create_future()
                invocations = []

                async def tool(args, context):
                    invocations.append(context.call_id)
                    if context.call_id == CALL.id:
                        started.set()
                        await release.wait()
                    return "tool result"

                tools = Tools([Tool(SPEC, tool, serial_per_request=True)])
                execute = tools.execute

                async def record(call, context, **options):
                    result = await execute(call, context, **options)
                    if call.id == queued.id:
                        queued_result.set_result(result)
                    return result

                model = ScriptModel(events(ToolReady(CALL), ToolReady(queued)))
                runtime, _ = self.setup_runtime(model, None, tools=tools)
                with patch.object(tools, "execute", new=record):
                    runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                    await asyncio.wait_for(started.wait(), 2)
                    release.set()
                    if close_now:
                        # 第一条释放锁后，close 先同步关停，再在等待者之后唤醒 worker 处理取消。
                        closing = asyncio.create_task(runtime.close())
                        self.addAsyncCleanup(asyncio.wait_for, closing, 2)
                    else:
                        runtime.stop_accepting()
                    self.assertEqual(await asyncio.wait_for(queued_result, 2), '{"error":"tool_cancelled"}')
                    await self.idle(runtime)
                self.assertEqual(invocations, [CALL.id])
                self.assertEqual(len(model.requests), 1)

    async def test_pure_tool_does_not_call_channel_and_records_failure(self):
        async def tool(args, context):
            raise RuntimeError("internal details")

        model = ScriptModel(events(ToolReady(CALL)), events(TextDelta("done")))
        channel = Channel()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(len(channel.replies), 1)
        self.assertEqual([outcome.delivery_status for outcome in history.outcomes("main")], [None, DeliveryStatus.FULL])
        self.assertEqual(model.requests[1][0][-1:], [assistant_message("", (replace(CALL, result='{"error":"tool_failed"}'),))])

    async def test_delivery_statuses_persist_only_prefix_and_allow_next_turn(self):
        cases = [(DeliveryStatus.FULL, "abcdef"), (DeliveryStatus.PARTIAL, "abc"),
                 (DeliveryStatus.ZERO, ""), (DeliveryStatus.FAILED, ""),
                 (DeliveryStatus.UNKNOWN, "ab"), (DeliveryStatus.FULL, "bad prefix")]
        for status, confirmed in cases:
            with self.subTest(status=status, confirmed=confirmed):
                model = ScriptModel(events(TextDelta("abcdef")), events())
                channel = Channel(lambda info, text: Receipt(info.reply_id, status, confirmed))
                runtime, history = self.setup_runtime(model, channel)
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                await self.idle(runtime)
                runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
                await self.idle(runtime)
                prefix = "" if confirmed == "bad prefix" else confirmed
                saved = [row.message for row in history.read_after("main") if row.message.kind == "assistant"]
                self.assertEqual(saved, [] if status == DeliveryStatus.ZERO else [Message("assistant", prefix)])
                self.assertEqual(history.outcomes("main")[0].delivery_status,
                                 DeliveryStatus.UNKNOWN if confirmed == "bad prefix" else status)
                self.assertEqual([m.content for m in model.requests[1][0]],
                                 ["one", *([prefix] if prefix else []), "two"])
                self.assertEqual(len(channel.replies), 1)

    async def test_mixed_zero_delivery_keeps_tools(self):
        async def tool(args, context):
            return "ok"

        model = ScriptModel(events(TextDelta("not sent"), ToolReady(CALL)), events())
        channel = Channel(lambda info, text: Receipt(info.reply_id, DeliveryStatus.ZERO))
        runtime, _ = self.setup_runtime(model, channel, tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(model.requests[1][0][-1:], [assistant_message("", (replace(CALL, result="ok"),))])

    async def test_delivery_timeout_does_not_retry_and_does_not_hold_the_queue(self):
        release = asyncio.Event()

        class UnresponsiveChannel:
            async def deliver(self, reply):
                await release.wait()

        model = ScriptModel(events(TextDelta("unknown")), events())
        runtime, history = self.setup_runtime(model, UnresponsiveChannel())
        with patch("agent_companion.runtime.engine._DELIVERY_TIMEOUT", .01):
            runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
            runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
            await self.idle(runtime)
        self.assertEqual(history.outcomes("main")[0].delivery_status, DeliveryStatus.UNKNOWN)
        self.assertEqual([m.content for m in model.requests[1][0]], ["one", "two"])

    async def test_terminal_uses_completion_time_and_rejects_late_progress(self):
        loop = asyncio.get_running_loop()
        for idle in (None, 2):
            for on_time in (False, True):
                with self.subTest(idle=idle, on_time=on_time):
                    clock = [loop.time()]
                    entered, release = asyncio.Event(), asyncio.Event()

                    def jump():
                        clock[0] += 3

                    class TimedChannel:
                        async def deliver(self, reply):
                            full = "".join([part async for part in reply])
                            reply.report_progress(reply.info.reply_id, 2, "early")
                            entered.set()
                            await release.wait()
                            if on_time:
                                # 任务结束后、等待方恢复前让时钟跨过截止。
                                loop.call_soon(jump)
                            else:
                                jump()
                                reply.report_progress(reply.info.reply_id, 4, full)
                            return Receipt(reply.info.reply_id, DeliveryStatus.FULL, full)

                    model = ScriptModel(events(TextDelta("early late")))
                    runtime, history = self.setup_runtime(model, TimedChannel(), delivery_idle_timeout=idle)
                    with (patch.object(loop, "time", new=lambda: clock[0]),
                          patch.object(loop, "slow_callback_duration", float("inf")),
                          patch("agent_companion.runtime.engine._DELIVERY_TIMEOUT", 2)):
                        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                        await entered.wait()
                        release.set()
                        await runtime.wait_idle()
                    expected = (DeliveryStatus.FULL, "early late") if on_time else (
                        DeliveryStatus.UNKNOWN, "early" if idle is not None else "")
                    self.assertEqual((history.outcomes("main")[0].delivery_status,
                                      history.tail("main", 1)[0].message.content), expected)

    async def test_downstream_cancellation_does_not_cancel_the_queue_worker(self):
        async def tool(args, context):
            raise asyncio.CancelledError

        class CancellingChannel:
            async def deliver(self, reply):
                raise asyncio.CancelledError

        model = ScriptModel(events(TextDelta("not confirmed"), ToolReady(CALL)), events())
        runtime, history = self.setup_runtime(model, CancellingChannel(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(history.outcomes("main")[0].delivery_status, DeliveryStatus.UNKNOWN)
        self.assertEqual(model.requests[-1][0][1:], [assistant_message("", (replace(CALL, result='{"error":"tool_cancelled"}'),)),
                                                    Message("user", "two")])

    async def test_watchdog_ignores_late_receipts_and_cleanup_errors(self):
        for cleanup_error in (False, True):
            with self.subTest(cleanup_error=cleanup_error):
                cancelled, release, cleaned = (asyncio.Event() for _ in range(3))
                abandoned, remaining = [], []

                class SlowCleanupChannel(Channel):
                    async def deliver(self, reply):
                        prefix = await anext(reply)
                        if prefix != "first":
                            reply.report_progress("wrong reply", 2, "next")
                            if reply.progress != (0, ""):
                                raise AssertionError("accepted another reply's progress")
                            text = prefix + "".join([part async for part in reply])
                            return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)
                        reply.report_progress(reply.info.reply_id, 10, "first")
                        reply.report_progress(reply.info.reply_id, 20, "first invalid")
                        reply.report_progress(reply.info.reply_id, 5, "first stale")
                        try:
                            while True:
                                reply.report_progress(reply.info.reply_id, 10, "first")
                                await asyncio.sleep(.002)
                        except asyncio.CancelledError:
                            abandoned.append(reply.abandoned)
                            remaining.extend([part async for part in reply])
                            cancelled.set()
                            await release.wait()
                            reply.report_progress(reply.info.reply_id, 30, "first stale buffer")
                            self_snapshot.append(reply.progress)
                            cleaned.set()
                            if cleanup_error:
                                raise RuntimeError("late cleanup")
                            return Receipt(reply.info.reply_id, DeliveryStatus.FULL, "first stale buffer")

                self_snapshot = []
                model = ScriptModel(events(TextDelta("first"), TextDelta(" stale buffer")), events(TextDelta("next")))
                runtime, history = self.setup_runtime(model, SlowCleanupChannel(),
                                                      delivery_idle_timeout=.02)
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
                try:
                    await asyncio.wait_for(cancelled.wait(), 2)
                    await self.idle(runtime)
                    self.assertFalse(cleaned.is_set())
                    self.assertEqual(abandoned, [True])
                    self.assertEqual(remaining, [])
                    outcomes = history.outcomes("main")
                    self.assertEqual([item.delivery_status for item in outcomes],
                                     [DeliveryStatus.UNKNOWN, DeliveryStatus.FULL])
                finally:
                    release.set()
                await asyncio.wait_for(cleaned.wait(), 2)
                self.assertEqual(history.outcomes("main"), outcomes)
                self.assertEqual(self_snapshot, [(10, "first")])
                self.assertEqual([m.content for m in model.requests[1][0]], ["one", "first", "two"])
                self.assertEqual([row.message.content for row in history.read_after("main")], ["one", "first", "two", "next"])

    async def test_background_reply_is_queued_only_after_atomic_history_and_tool_completion(self):
        tool_started, tool_released = asyncio.Event(), asyncio.Event()

        async def tool(args, context):
            tool_started.set()
            await tool_released.wait()
            return "ok"

        class Background(Channel):
            def select_delivery(self, reply):
                return ReplyDelivery(self.deliver, after_commit=self.enqueue, require_complete_model=True)

            async def deliver(self, reply):
                text = "".join([part async for part in reply])
                return Receipt(reply.info.reply_id, DeliveryStatus.FULL, text)

            def enqueue(self, info, text):
                self.replies.append((info, text, history.read_after("main")))

        async def failed():
            yield TextDelta("unfinished")
            raise ModelError("model_transport")

        model = ScriptModel(events(TextDelta("start"), ToolReady(CALL)), events(TextDelta("end")), failed(),
                            events(TextDelta("not committed")))
        channel = Background()
        runtime, history = self.setup_runtime(model, channel, tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await asyncio.wait_for(tool_started.wait(), 1)
        self.assertEqual(channel.replies, [])
        tool_released.set()
        await self.idle(runtime)
        self.assertEqual([item[1] for item in channel.replies], ["start", "end"])
        self.assertEqual([row.message.kind for row in channel.replies[0][2]], ["user", "assistant"])
        self.assertEqual([item.delivery_status for item in history.outcomes("main")],
                         [DeliveryStatus.FULL, DeliveryStatus.FULL])

        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
        await asyncio.wait_for(runtime.wait_idle(), 2)
        self.assertEqual(runtime.last_failure, "model_failed")
        self.assertNotIn("unfinished", [row.message.content for row in history.read_after("main")])
        with patch.object(history, "finalize_reply", side_effect=ValueError("simulated write failure")):
            runtime.submit_messages([MessageDelivery(Message("user", "three"), "trigger")])
            await asyncio.wait_for(runtime.wait_idle(), 2)
            self.assertEqual(runtime.last_failure, "runtime_failed")
        self.assertEqual([item[1] for item in channel.replies], ["start", "end"])

    async def test_runtime_close_still_cancels_parent_instead_of_committing_child_failures(self):
        delivery_started, delivery_cancelled, tool_started, tool_cancelled = (asyncio.Event() for _ in range(4))

        class HangingChannel:
            async def deliver(self, reply):
                reply.select_voice_delivery()
                delivery_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    delivery_cancelled.set()

        async def tool(args, context):
            tool_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                tool_cancelled.set()

        model_closed = asyncio.Event()
        late_calls = []

        class Model:
            async def stream(self, messages, tools, *, thinking, instructions=None):
                yield TextDelta("waiting")
                yield ToolReady(CALL)
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    yield ToolReady(ToolCall("late", SPEC.name, "{}"))
                finally:
                    model_closed.set()

        async def check_tool(args, context):
            if context.call_id == CALL.id:
                return await tool(args, context)
            late_calls.append(context.call_id)
            return "unexpected"

        runtime, history = self.setup_runtime(Model(), HangingChannel(), tools=Tools([Tool(SPEC, check_tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "started"), "trigger")])
        await asyncio.wait_for(asyncio.gather(delivery_started.wait(), tool_started.wait()), 2)
        self.assertIsNotNone(runtime.active_run)
        runtime.submit_messages([MessageDelivery(Message("user", "discarded on close"), "trigger")])
        await asyncio.wait_for(runtime.close(), 2)
        self.assertIsNone(runtime.active_run)
        await asyncio.wait_for(asyncio.gather(delivery_cancelled.wait(), tool_cancelled.wait(), model_closed.wait()), 2)
        self.assertEqual(late_calls, [])
        self.assertEqual(history.outcomes("main"), [])
        _, snapshot = history.context_snapshot("main")
        self.assertEqual([row.message.content for row in snapshot], ["started", ""])
        self.assertFalse(snapshot[-1].active_reply)
        self.assertEqual(snapshot[-1].message.tool_calls, (CALL,))

    async def test_reply_identity_precedes_first_output(self):
        loop = asyncio.get_running_loop()
        model_started, release_model = asyncio.Event(), asyncio.Event()
        model_times, seen = [], []

        async def delayed():
            model_times.append(loop.time())
            model_started.set()
            await release_model.wait()
            yield TextDelta("discarded")

        class DiscardingChannel:
            async def deliver(self, reply):
                seen.append(reply.info)
                return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)

        model = ScriptModel(delayed)
        runtime, history = self.setup_runtime(model, DiscardingChannel())
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await asyncio.wait_for(model_started.wait(), 2)
        newer_input_started = loop.time()
        self.assertEqual(seen, [])
        release_model.set()
        await self.idle(runtime)
        self.assertLessEqual(seen[0].started_at, model_times[0])
        self.assertLess(seen[0].started_at, newer_input_started)
        self.assertEqual(history.outcomes("main")[0].delivery_status, DeliveryStatus.ZERO)
        self.assertEqual([row.message for row in history.read_after("main")], [Message("user", "one")])

    async def test_timeout_and_model_failure_set_terminal_states_and_keep_confirmed(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                async def incomplete():
                    yield TextDelta("already sent")
                    # 即使替身提前交付了包，也不能在流失败或超时后保存。
                    yield AssistantPartsReady((Reasoning(PrivateData(bytes(16), b"discard on failure")),))
                    if timeout:
                        await asyncio.Event().wait()
                    raise ModelError("truncated_stream")

                model = ScriptModel(incomplete, events())
                runtime, history = self.setup_runtime(model, Channel(),
                                                      settings=RuntimeSettings(model_idle_timeout=.01))
                runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
                runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
                await self.idle(runtime)
                outcomes = history.outcomes("main")
                self.assertEqual(outcomes[0].model_status, "model_timeout" if timeout else "model_failed")
                self.assertNotEqual(outcomes[0].run_id, outcomes[1].run_id)
                self.assertEqual([m.content for m in model.requests[1][0]], ["one", "already sent", "two"])
                self.assertFalse(reasoning_parts(history.read_after("main")[1].message))

    async def test_model_failure_still_finishes_started_tool_in_same_group(self):
        async def failed():
            yield ToolReady(CALL)
            raise ModelError("truncated_stream")

        async def tool(args, context):
            return "done despite model failure"

        model = ScriptModel(failed, events())
        runtime, history = self.setup_runtime(model, Channel(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(history.outcomes("main")[0].model_status, "model_failed")
        self.assertEqual(model.requests[1][0][1:2], [assistant_message("", (replace(CALL, result="done despite model failure"),))])

    async def test_failed_reasoning_is_never_reused_as_a_complete_protocol_field(self):
        unfinished = PrivateData(_replay_key(MODEL_NAME), b"unfinished reasoning")
        complete = PrivateData(_replay_key(MODEL_NAME), b"complete reasoning")

        async def failed():
            yield AssistantPartsReady((Reasoning(unfinished),))
            yield TextDelta("confirmed prefix")
            yield ToolReady(CALL)
            raise ModelError("truncated_stream")

        async def tool(args, context):
            return "completed tool result"

        model = ScriptModel(failed, events(TextDelta("new answer"), AssistantPartsReady((Reasoning(complete),))))
        model.history_replay_bytes = DeepSeek(None).history_replay_bytes
        runtime, history = self.setup_runtime(model, Channel(), tools=Tools([Tool(SPEC, tool)]), thinking=True)
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        runtime.submit_messages([MessageDelivery(Message("user", "two"), "trigger")])
        await self.idle(runtime)
        raw = [item.message for item in history.read_after("main")]
        self.assertEqual(raw[1], assistant_message("confirmed prefix", (replace(CALL, result="completed tool result"),)))
        self.assertEqual(reasoning_parts(raw[-1]), (complete,))
        self.assertIsNone(history.summary("main"))
        self.assertEqual(len(model.requests), 2)
        projected, tools, thinking = model.requests[1]
        self.assertTrue(thinking)
        self.assertEqual(tools, (SPEC,))
        request = build_request(projected, tools, thinking=thinking)
        self.assertEqual(request["messages"][1]["role"], "assistant")
        prompt = repr(request)
        self.assertIn("confirmed prefix", prompt)
        self.assertIn("completed tool result", prompt)
        self.assertNotIn("unfinished reasoning", prompt)

    async def test_invalid_tool_arguments_never_invoke_the_handler(self):
        invoked = []

        async def tool(args, context):
            invoked.append(args)
            return "wrong"

        broken = ToolCall("broken", "test", '{"a":')
        model = ScriptModel(events(ToolReady(broken)), events())
        runtime, _ = self.setup_runtime(model, Channel(), tools=Tools([Tool(SPEC, tool)]))
        runtime.submit_messages([MessageDelivery(Message("user", "one"), "trigger")])
        await self.idle(runtime)
        self.assertEqual(invoked, [])
        self.assertEqual(model.requests[1][0][-1].tool_calls[0].result, '{"error":"invalid_arguments"}')
