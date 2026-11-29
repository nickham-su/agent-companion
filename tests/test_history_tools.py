from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jieba

from agent_companion.app import running_agent
from agent_companion.config import Settings
from agent_companion.images import UNAVAILABLE_IMAGE
from agent_companion.models._request import input_content
from agent_companion.protocol import (OMITTED_INPUT_IMAGE, AgentReply, AsyncToolResult, DeliveryStatus, Image,
                                      Message, PrivateData, Reasoning, Text, TextDelta, TimerFired, ToolCall, UserSource)
from agent_companion.runtime.history_tools import READ_HISTORY, SEARCH_HISTORY, make_history_tools
from agent_companion.runtime.instructions import load_roles
from agent_companion.runtime.sqlite_access import SQLiteAccess
from agent_companion.runtime.tools import ToolContext, Tools
from agent_companion.storage import _history_search
from agent_companion.storage.sqlite import History, ReplyOutcome, Summary


class TokenizerStartupTests(unittest.TestCase):
    def test_cold_start_loads_bundled_dictionary_outside_transaction_without_cache(self):
        tokenizer = jieba.Tokenizer()
        build = tokenizer.gen_pfdict
        with closing(sqlite3.connect(":memory:")) as connection:
            def build_dictionary(file):
                self.assertFalse(connection.in_transaction)
                return build(file)

            with (patch.object(_history_search, "_TOKENIZER", tokenizer),
                  patch.object(tokenizer, "gen_pfdict", side_effect=build_dictionary) as load,
                  patch.object(tokenizer, "initialize", side_effect=AssertionError("jieba disk cache")),
                  patch.object(tempfile, "gettempdir", side_effect=AssertionError("temp directory lookup")),
                  patch.object(tempfile, "mkstemp", side_effect=AssertionError("cache file creation")),
                  patch.object(sqlite3, "connect", return_value=connection),
                  closing(History(":memory:")) as history):
                self.assertTrue(tokenizer.initialized)
                message_id, = history.append("main", (Message("user", "我们讨论切换模型"),))
                self.assertEqual([row.message_id for row in history.search("main", keyword="模型")], [message_id])
                load.assert_called_once()


class HistoryToolsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.history = self.enterContext(closing(History(":memory:")))
        self.tools = Tools(make_history_tools(self.history, SQLiteAccess(retry_locks=False, stopped=lambda: False)))

    async def call_raw(self, name, arguments, *, session="main"):
        return await self.tools.execute(ToolCall("fixture", name, arguments), ToolContext(session, "run", "fixture"))

    async def call(self, name, *, session="main", **args):
        return json.loads(await self.call_raw(name, json.dumps(args), session=session))

    async def search(self, keyword, **kwargs):
        return (await self.call(SEARCH_HISTORY, keyword=keyword, **kwargs))["matches"]

    async def test_chinese_mixed_literal_time_and_ranking(self):
        with patch("agent_companion.storage.sqlite.time", return_value=100):
            older, newer, broad = self.history.append("main", (
                Message("user", "我们讨论切换模型并使用SQLite检索历史消息"),
                Message("user", "我们讨论切换模型并使用SQLite检索历史消息"),
                Message("user", "模型 " + "其他词语 " * 80),
            ))
        with patch("agent_companion.storage.sqlite.time", return_value=101):
            current, = self.history.append("main", (Message("user", "模型新版本"),))
        self.history.append("other", (Message("user", "切换模型 SQLite历史"),))
        for query in ("模型", "切换模型", "sqlite 历史消息", "SQLite历史"):
            limit = 2 if query != "模型" else 10
            results = await self.search(query, since=100, until=101, limit=limit)
            expected = [newer, older, broad] if query == "模型" else [newer, older]
            self.assertEqual([row["message_id"] for row in results], expected)
            self.assertEqual(results[0]["created_at"], 100)
            self.assertIn("切换模型", results[0]["excerpt"])
        self.assertEqual([row["message_id"] for row in await self.search("模型", since=101)], [current])
        self.assertEqual(await self.search('"sqlite" OR "missing"'), [])
        self.assertEqual(await self.search("sqlit*"), [])
        self.assertEqual(await self.search('"：*（）-'), [])
        self.assertEqual(self.history.search("main", keyword="（）"), [])
        for keyword in (None, "", " \t\n\u3000"):
            self.assertEqual(self.history.search("main", keyword=keyword)[0].message_id, current)
        for keyword in ("", " \t\n\u3000"):
            self.assertEqual(await self.call(SEARCH_HISTORY, keyword=keyword), {"error": "invalid_arguments"})

    async def test_image_boundaries_do_not_join_words_but_adjacent_text_does(self):
        message_id, = self.history.append("main", (Message("user", (
            Text("micro"), Text("scope"), Image(".agent/images/" + "b" * 32), Text("needle"),
            OMITTED_INPUT_IMAGE, Text("keyboard"), UNAVAILABLE_IMAGE, Text("screen "),
            Image(".agent/images/" + "c" * 32), Text("final"),
        )),))
        expected = "microscope\nneedle\nkeyboard\nscreen final"
        for query in ("microscope", "needle keyboard", "screen final"):
            (hit,) = await self.search(query)
            self.assertEqual((hit["message_id"], hit["excerpt"]), (message_id, expected))
        for query in ("microscopeneedle", "needlekeyboard", "scope", "图片不可用", "未见图"):
            self.assertEqual(await self.search(query), [])
        (row,) = (await self.call(READ_HISTORY, message_id=message_id))["messages"]
        self.assertEqual(row["text"], expected)

    async def test_only_han_is_segmented_and_accents_keep_fts_behavior(self):
        for session, body in (("main", "讨论SQLite模型café版本"), ("other", "讨论SQLite模型cafe\u0301版本")):
            message_id, = self.history.append(session, (Message("user", body),))
            for query in ("café", "CAFE", "cafe\u0301", "SQLite模型", "模型cafe"):
                (hit,) = await self.search(query, session=session)
                self.assertEqual((hit["message_id"], hit["excerpt"]), (message_id, body))
            self.assertEqual(await self.search("caf*", session=session), [])
            self.assertEqual(await self.search('"café" OR "missing"', session=session), [])
            (row,) = (await self.call(READ_HISTORY, session=session, message_id=message_id))["messages"]
            self.assertEqual(row["text"], body)

    async def test_long_excerpt_preserves_original_accent_at_late_match(self):
        # 前缀同时包含分解重音和多字节字符，使原文偏移不同于折叠后的偏移。
        # 折叠后前缀为 4095 字符，命中跨越回退扫描的分块边界。
        prefix = "前言 " + "e\u0301 " * 2046
        for session, keyword, original in (("composed", "cafe", "café"),
                                           ("decomposed", "café", "cafe\u0301")):
            with self.subTest(session=session):
                body = prefix + original + " 后记" * 40
                message_id, = self.history.append(session, (Message("user", body),))
                (hit,) = await self.search(keyword, session=session)
                self.assertEqual(hit["message_id"], message_id)
                self.assertIn(original, hit["excerpt"])
                self.assertEqual(hit["excerpt"], body[len(prefix) - 25:len(prefix) + 75])

    async def test_visibility_and_state_context(self):
        private = PrivateData(bytes(16), b"hiddenreasoning")
        user, internal, event = self.history.append("main", (
            Message("user", (Text("委派任务"), Image(".agent/images/" + "a" * 32),
                             OMITTED_INPUT_IMAGE, UNAVAILABLE_IMAGE), source=UserSource("delegation")),
            Message("user", "internalmarker", source=UserSource("internal")),
            Message("state_event", "通话已接通 stateeventmarker"),
        ))
        foreign, = self.history.append("other", (Message("user", "foreignmarker"),))
        call = ToolCall("call", SEARCH_HISTORY, '{"keyword":"argumentmarker"}')
        with self.history.own_reply("staged"):
            self.history.stage_tool_calls("main", "staged", Message("assistant", (call, Reasoning(private))))
            self.history.record_tool_result("main", "staged", call.id, "tooloutputmarker")
            staged_id = self.history.read_after("main")[-1].message_id
            self.assertEqual(await self.call(READ_HISTORY, message_id=staged_id), {"error": "not_found"})
            result = await self.call(READ_HISTORY, message_id=user, after=5)
            self.assertEqual([row["message_id"] for row in result["messages"]], [user, event])
            settled, = self.history.finalize_reply(
                ReplyOutcome("staged", "main", "run", "interrupted", DeliveryStatus.PARTIAL),
                (Message("assistant", (Text("已确认的语音前缀", private), call, Reasoning(private))),),
            )
        self.assertEqual(settled, staged_id)
        self.history.append("main", (Message("assistant", (ToolCall("pure", READ_HISTORY, "{}", "pureoutput"),)),))
        for hidden in ("stateeventmarker", "foreignmarker", "argumentmarker", "tooloutputmarker", "pureoutput",
                       "hiddenreasoning", "internalmarker", "图片不可用", "未见图", "images"):
            self.assertEqual(await self.search(hidden), [], hidden)
        self.assertEqual([row["message_id"] for row in await self.search("委派任务")], [user])
        self.assertEqual([row["message_id"] for row in await self.search("前缀")], [settled])
        result = await self.call(READ_HISTORY, message_id=event, before=5, after=5)
        self.assertEqual([(row["kind"], row["text"]) for row in result["messages"]],
                         [("user", "委派任务"), ("state_event", "通话已接通 stateeventmarker"),
                          ("assistant", "已确认的语音前缀")])
        for invisible in (foreign, internal, 100000):
            self.assertEqual(await self.call(READ_HISTORY, message_id=invisible, before=5, after=5),
                             {"error": "not_found"})
        self.assertEqual(await self.call(READ_HISTORY, message_id=foreign, session="other"), {
            "messages": [{"message_id": foreign, "created_at": self.history.read_after("other")[0].created_at,
                          "kind": "user", "text": "foreignmarker", "offset": 0, "next_offset": None}]})

    async def test_async_readable_body_without_payload_and_compaction(self):
        generic_result = AsyncToolResult("differentfuturekind", {"fieldmarker": "valueonly"}, text="独立的报告正文")
        generic = Message("async_tool_result", async_result=generic_result)
        ids = self.history.append("main", (
            Message("user", "我们讨论旧版设计"),
            generic,
            AgentReply("childonly", "runonly", result="风险评估已经完成").to_history_message(),
            TimerFired("timeronly", 1, 1, False, "记得核对进度").to_history_message(),
        ))
        self.history.save_summary("main", Summary(ids[1], "summaryonly"))
        self.assertNotIn(ids[0], [entry.message_id for entry in self.history.context_snapshot("main")[1]])
        for term, message_id in zip(("旧版设计", "报告正文", "风险评估", "核对进度"), ids):
            (hit,) = await self.search(term)
            self.assertEqual(hit["message_id"], message_id)
            (row,) = (await self.call(READ_HISTORY, message_id=message_id))["messages"]
            self.assertEqual(row["text"], hit["excerpt"])
        self.assertEqual([row["message_id"] for row in await self.search("定时器已到期")], [ids[-1]])
        for hidden in ("fieldmarker", "valueonly", "differentfuturekind", "childonly", "runonly", "timeronly",
                       "summaryonly"):
            self.assertEqual(await self.search(hidden), [], hidden)
        self.assertEqual(input_content(self.history.read_after("main")[1].message),
                         '[异步工具通知]\n{"kind":"differentfuturekind","payload":{"fieldmarker":"valueonly"}}')

    async def test_chunking_and_worst_case_json_output(self):
        body = "模型" + "\x01" * 2200 + "😀结尾"
        ids = self.history.append("main", (Message("user", body) for _ in range(11)))
        raw_matches = await self.call_raw(SEARCH_HISTORY, '{"keyword":"模型","limit":10}')
        self.assertLess(len(raw_matches.encode("utf-8")), 8192)
        self.assertEqual(len(json.loads(raw_matches)["matches"]), 10)
        raw_window = await self.call_raw(READ_HISTORY, json.dumps({"message_id": ids[5], "before": 5, "after": 5}))
        self.assertLess(len(raw_window.encode("utf-8")), 8192)
        window = json.loads(raw_window)["messages"]
        self.assertEqual([row["message_id"] for row in window], ids)
        for target in (window[0], window[5]):
            parts = [target["text"]]
            offset = target["next_offset"]
            while offset is not None:
                result = await self.call(READ_HISTORY, message_id=target["message_id"], offset=offset)
                (piece,) = result["messages"]
                self.assertEqual(piece["offset"], offset)
                parts.append(piece["text"])
                offset = piece["next_offset"]
            self.assertEqual("".join(parts), body)
        self.assertEqual(await self.call(READ_HISTORY, message_id=ids[0], offset=len(body) + 1),
                         {"error": "invalid_offset"})

    async def test_strict_arguments(self):
        for name, raw in (
            (SEARCH_HISTORY, '{"keyword":"x","keyword":"y"}'),
            (SEARCH_HISTORY, '{"keyword":"x","limit":true}'),
            (SEARCH_HISTORY, '{"keyword":"x","limit":11}'),
            (SEARCH_HISTORY, '{"keyword":"x","since":1e999}'),
            (SEARCH_HISTORY, '{"keyword":"x","since":3,"until":2}'),
            (SEARCH_HISTORY, '{"keyword":"x","session_id":"other"}'),
            (SEARCH_HISTORY, json.dumps({"keyword": "a" * 257})),
            (READ_HISTORY, '{"message_id":true}'),
            (READ_HISTORY, '{"message_id":9223372036854775808}'),
            (READ_HISTORY, '{"message_id":1,"before":6}'),
            (READ_HISTORY, '{"message_id":1,"after":-1}'),
            (READ_HISTORY, '{"message_id":1,"offset":1.5}'),
            (READ_HISTORY, '{"message_id":1,"session_id":"other"}'),
        ):
            with self.subTest(name=name, raw=raw):
                self.assertEqual(json.loads(await self.call_raw(name, raw)), {"error": "invalid_arguments"})

    async def test_roles_opt_in_to_tools_independently(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=Path.cwd())))
        agents = root / "agents"
        agents.mkdir()
        role = agents / "main.md"

        class PlaceholderModel:
            async def stream(self, messages, tools, *, thinking, instructions=None):
                yield TextDelta("fixture")

        for names in ([], [SEARCH_HISTORY], [SEARCH_HISTORY, READ_HISTORY]):
            role.write_text(f'+++\nmodel_id = "chat"\ntools = {json.dumps(names)}\n+++\n测试角色\n', encoding="utf-8")
            async with running_agent(Settings(), self.history, PlaceholderModel(), object(), session_id="main",
                                     roles=load_roles(root)) as (runtime, _):
                self.assertEqual([spec.name for spec in runtime._tools.specs], names)
