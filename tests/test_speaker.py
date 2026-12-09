import asyncio
from collections import deque
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import datetime
from io import BytesIO
import json
from math import isclose, nextafter, pi, sin
import os
import re
from pathlib import Path
import sqlite3
from struct import pack
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

import httpx

from agent_companion.channels.feishu.channel import FeishuInput
from agent_companion.config import ConfigError, VoiceSettings, _load_voice
from agent_companion.feishu_private import _Route
from agent_companion.images import save_image
from agent_companion.models.deepseek import DeepSeek
from agent_companion.protocol import (ChannelUser, DeliveryStatus, Message, MessageDelivery, Text, TextDelta,
                                      TextSendResult, ToolCall, ToolReady)
from agent_companion.runtime.compaction import Prefix
from agent_companion.runtime.end_run import END_RUN_TOOL, END_RUN_TOOL_NAME
from agent_companion.runtime.engine import Runtime
from agent_companion.runtime.speaker_tools import AUTHORIZE, CLEAR, STATUS, make_speaker_tools
from agent_companion.runtime.sqlite_access import SQLiteAccess
from agent_companion.runtime.tools import ToolContext, Tools
from agent_companion.session_scheduler import SessionSchedulers
from agent_companion.speech.speaker import CAMPP_MODEL, CampPlus, SpeakerProfiles
from agent_companion.speech.vad import INPUT_FRAMES, INPUT_RATE
from agent_companion.speech.voice import VoiceChannel
from agent_companion.storage.sqlite import FeishuBindingError, History, Summary, _SCHEMA

from test_bailian_speech import _opus
from test_message_support import PNG_BYTES, PNG_URL, image_workspace, tool_calls
from test_voice import _ASR, _Device, _SETTINGS, _TTS, _Vad, _reply, _until
from test_voice_segments import _ASR as _SegmentASR
from test_voice_stream import _StreamASR


_PEER, _OTHER = ChannelUser("fixture-a"), ChannelUser("fixture-b")
_ACCOUNT = "fixture-account"
_OWNER = pack("<h", 1000) * INPUT_FRAMES
_BYSTANDER = pack("<h", 2000) * INPUT_FRAMES
_WEAK = pack("<h", 1) * INPUT_FRAMES
_QUIET = bytes(len(_OWNER))


def _embed(pcm):
    return (1.0, 0.0) if pcm.count(_OWNER[:2]) * 2 > len(pcm) // 2 else (0.0, 1.0)


def _feed(channel, pcm, count=1, *, missed=False):
    for _ in range(count):
        channel._process(missed, pcm != _QUIET, pcm)


def _frame(index):
    return pack("<h", index) * INPUT_FRAMES


def _opening_hot(index):
    return index not in (1, 2, 3, 7, 17, 23, 28, 34)


def _comparison_scores(*scores):
    scores = iter(scores)

    def compare(*_):
        job = asyncio.get_running_loop().create_future()
        job.set_result(next(scores))
        return job

    return Mock(side_effect=compare)


def _read_wav(file):
    with wave.open(BytesIO(file.data), "rb") as wav:
        return wav.readframes(wav.getnframes())


async def _settle(service):
    while service._job is not None:
        await asyncio.wait_for(asyncio.shield(service._job), 1)
        await asyncio.sleep(0)


class SpeakerSettingsTest(unittest.TestCase):
    def test_explicit_pair_and_finite_cosine_threshold(self):
        root = Path("settings") / "fixture.toml"
        model = Path("models") / CAMPP_MODEL
        self.assertIsNone(VoiceSettings().speaker_model)
        settings = _load_voice({"speaker_model": str(model), "speaker_reject_threshold": -0.25}, root)
        self.assertEqual(settings.speaker_model, root.parent / model)
        self.assertEqual(settings.speaker_reject_threshold, -0.25)
        for invalid in (True, "0.4", float("nan"), float("inf"), -1, 1):
            with self.subTest(invalid=invalid), self.assertRaises(ConfigError):
                VoiceSettings(speaker_model=model, speaker_reject_threshold=invalid)
        with self.assertRaises(ConfigError):
            VoiceSettings(speaker_model=model)
        with self.assertRaises(ConfigError):
            VoiceSettings(speaker_reject_threshold=0)

    def test_match_minimum_accepts_only_finite_numbers_in_closed_range(self):
        root = Path("settings") / "fixture.toml"
        key = "speaker_match_min_speech_seconds"
        self.assertEqual(getattr(_load_voice({}, root), key), 0.4)
        for seconds in (0.1, 0.4, 1.0, 1):
            with self.subTest(seconds=seconds):
                self.assertEqual(getattr(_load_voice({key: seconds}, root), key), seconds)
        for invalid in (nextafter(0.1, 0), nextafter(1.0, 2), True, "0.4", None, float("nan"), float("inf"),
                        -float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ConfigError, key):
                _load_voice({key: invalid}, root)

    def test_match_minimum_rounds_up_at_exact_frame_boundaries(self):
        for seconds, expected in ((0.1, 4), (0.4, 13), (1.0, 32), (0.352, 11), (nextafter(0.352, 1), 12)):
            with self.subTest(seconds=seconds):
                settings = replace(_SETTINGS, speaker_match_min_speech_seconds=seconds)
                voice = VoiceChannel(_ASR(), _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                self.assertEqual(voice._speaker_match_frames, expected)

    def test_existing_v6_keeps_data_and_owner_scope(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.sqlite"
            with closing(sqlite3.connect(path)) as old, old:
                old.executescript(_SCHEMA)
                old.execute("PRAGMA user_version = 6")
                old.execute("INSERT INTO feishu_private_account VALUES (1, ?, 17)", (_ACCOUNT,))
                old.execute("INSERT INTO messages (session_id, created_at, kind, parts, history_text) "
                            "VALUES ('known', 1, 'state_event', ?, '已有事件')",
                            ('[{"type":"text","text":"已有事件"}]',))
            with closing(History(path, feishu_private_owner=_ACCOUNT)) as db:
                self.assertEqual(db.check_feishu_private(_ACCOUNT), 17)
                self.assertEqual(db.tail("known", 1)[0].message.text, "已有事件")
                self.assertEqual(db._db.execute("PRAGMA user_version").fetchone()[0], 6)
                service = SpeakerProfiles(db, _ACCOUNT, threshold=0.5, embed=_embed)
                service.authorize(_PEER, True)
                service.authorize(_OTHER, False)
                with self.assertRaises(FeishuBindingError):
                    SpeakerProfiles(db, "other-account", threshold=0.5, embed=_embed).profile(_PEER)
            with closing(History(path, feishu_private_owner=_ACCOUNT)) as db:
                service = SpeakerProfiles(db, _ACCOUNT, threshold=0.5, embed=_embed)
                self.assertIs(service.profile(_PEER).authorization, True)
                self.assertIs(service.profile(_OTHER).authorization, False)
                self.assertIsNone(service.profile(_PEER).template)
                self.assertFalse(service.profile(_PEER).effective)
                self.assertEqual([row[1] for row in db._db.execute("PRAGMA table_info(feishu_speaker_consent)")],
                                 ["account", "peer", "authorized"])

    @unittest.skipUnless(os.environ.get("AGENT_COMPANION_CAMPP_SMOKE_MODEL"), "需要显式指定本地 CAM++ 工件")
    def test_model_smoke_on_synthetic_pcm(self):
        path = Path(os.environ["AGENT_COMPANION_CAMPP_SMOKE_MODEL"])
        model = CampPlus(path)
        pcm = b"".join(pack("<h", int(4000 * sin(2 * pi * 177 * i / 16_000))) for i in range(4 * 16_000))
        for frames in (25, 63, 125, 13, 4):
            with self.subTest(frames=frames):
                embedding = model(pcm[:frames * INPUT_FRAMES * 2])
                if frames in (13, 4) and embedding is None:
                    self.skipTest("该长度的合成片段未提取到声纹，无法评分")
                self.assertIsNotNone(embedding)
                self.assertEqual(len(embedding), 192)
                self.assertTrue(isclose(sum(value * value for value in embedding), 1.0))


class SpeakerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = History(":memory:")
        self.addCleanup(self.db.close)
        self.db.bind_feishu_private(_ACCOUNT, started_ms=0)
        self.service = self.service_with(_embed)

    def service_with(self, embed, *, threshold=0.5):
        return SpeakerProfiles(self.db, _ACCOUNT, threshold=threshold, embed=embed)

    def speaker_tools(self, agent, *, explicit_end=False):
        tools = make_speaker_tools(self.service, _PEER, session_id=agent.session_id, agent_id=agent.agent_id,
                                   sqlite=SQLiteAccess(retry_locks=False, stopped=lambda: False),
                                   send_text=AsyncMock(return_value=TextSendResult.SENT))
        return Tools((*tools, END_RUN_TOOL) if explicit_end else tools)

    async def sample(self, call, *segments):
        turn = call.enrollment()
        self.assertIsNotNone(turn)
        for pcm, count in segments:
            for _ in range(count):
                turn.append(pcm)
        turn.finish()
        await _settle(self.service)

    async def test_enrollment_duration_independent_turns_and_hangup(self):
        profile = self.service.profile(_PEER)
        call = self.service.call(_PEER, self.fail)
        self.assertIsNone(call.enrollment())
        self.service.authorize(_PEER, True)
        await self.sample(call, (_OWNER, 62))  # 下限 2 秒
        self.assertFalse(profile._samples)
        for _ in range(2):
            await self.sample(call, (_OWNER, 180))
        self.assertEqual([sample.frames for sample in profile._samples], [125] * 2)
        self.assertIsNone(profile.template)  # 长话轮不拆分，最多计 4 秒
        call.close()
        call = self.service.call(_PEER, self.fail)
        await self.sample(call, (_OWNER, 63))
        self.assertIsNotNone(profile.template)
        self.assertFalse(profile.effective)
        self.assertIsNone(self.service.profile(_OTHER).template)
        self.service.authorize(_PEER, False)
        self.assertIsNotNone(profile.template)  # 取消不清内存
        self.assertIsNone(call.gate(2, match_frames=13))
        restarted = self.service_with(_embed)
        self.assertIs(restarted.profile(_PEER).authorization, False)
        self.assertIsNone(restarted.profile(_PEER).template)

    async def test_total_time_quality_and_coherence(self):
        profile = self.service.authorize(_PEER, True)
        call = self.service.call(_PEER, self.fail)
        await self.sample(call, (_WEAK, 125))
        self.assertFalse(profile._samples)
        for _ in range(3):
            await self.sample(call, (_OWNER, 104))
        self.assertEqual(sum(sample.frames for sample in profile._samples), 312)
        self.assertIsNone(profile.template)  # 3 轮但只有 9.984 秒
        await self.sample(call, (_OWNER, 63))
        self.assertIsNotNone(profile.template)

    async def test_enrollment_uses_configured_threshold_and_logs_progress(self):
        def embed(pcm):
            return (1.0, 0.0) if _embed(pcm)[0] else (0.5, 0.75 ** 0.5)

        for threshold, decision in ((0.35, "accept"), (0.50, "accept"), (0.55, "reject")):
            with self.subTest(threshold=threshold):
                self.service = self.service_with(embed, threshold=threshold)
                profile = self.service.authorize(_PEER, True)
                call = self.service.call(_PEER, self.fail)
                with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                    await self.sample(call, (_OWNER, 32))
                    await self.sample(call, (_OWNER, 125))
                    await self.sample(call, (_BYSTANDER, 125))
                    self.assertEqual(len(profile._samples), 2 if decision == "accept" else 1)
                    await self.sample(call, (_OWNER, 125))
                log = "\n".join(diagnostic.output)
                self.assertIn(f"stage=enrollment_across_turns score=0.5000 threshold={threshold:.4f} "
                              f"decision={decision}", log)
                self.assertIn("outcome=too_short turn_seconds=1.02 collected_turns=0/3", log)
                self.assertIn("collected_turns=1/3 collected_seconds=4.00/10", log)
                if decision == "accept":
                    self.assertIn("outcome=template_ready", log)
                    self.assertIn("collected_turns=3/3 collected_seconds=12.00/10", log)
                    self.assertIsNotNone(profile.template)
                else:
                    self.assertIn("outcome=inconsistent_across_turns", log)
                    self.assertIn("consecutive_rejections=1/2", log)
                    self.assertEqual(len(profile._samples), 2)
                    self.assertEqual(profile._consecutive_rejections, 0)  # 又接纳了一轮，不再算连败。
                    self.assertIsNone(profile.template)
                self.assertNotIn(_PEER.key, log)
                self.assertNotIn(_ACCOUNT, log)

    async def test_enrollment_requires_matching_every_sample(self):
        third = pack("<h", 3000) * INPUT_FRAMES
        embeddings = {_OWNER[:2]: (1.0, 0.0), _BYSTANDER[:2]: (0.6, 0.8), third[:2]: (0.8, -0.6)}
        self.service = self.service_with(lambda pcm: embeddings[pcm[:2]])
        profile = self.service.authorize(_PEER, True)
        call = self.service.call(_PEER, self.fail)
        await self.sample(call, (_OWNER, 125))
        await self.sample(call, (_BYSTANDER, 125))
        # 第三个样本与第一个一致，但与第二个不一致，所以这一轮不能加入。
        await self.sample(call, (third, 125))
        self.assertEqual(len(profile._samples), 2)
        self.assertIsNone(profile.template)

    async def test_enrollment_resets_after_two_rejections_and_does_not_keep_them(self):
        profile = self.service.authorize(_PEER, True)
        call = self.service.call(_PEER, self.fail)
        with self.assertLogs("agent_companion.speech.speaker", "INFO") as diagnostic:
            await self.sample(call, (_BYSTANDER, 125))  # 第一轮录到旁人。
            await self.sample(call, (_OWNER, 125))
            self.assertEqual(len(profile._samples), 1)
            self.assertEqual(profile._consecutive_rejections, 1)
            await self.sample(call, (_OWNER, 62))  # 太短、无法提取：都不是比对失败。
            await self.sample(call, (_WEAK, 125))
            self.assertEqual(profile._consecutive_rejections, 1)
            await self.sample(call, (_OWNER, 125))
        self.assertFalse(profile._samples)
        self.assertEqual(profile._consecutive_rejections, 0)
        self.assertIn("consecutive_rejections=2/2", "\n".join(diagnostic.output))
        self.assertIn("outcome=pool_reset turn_seconds=4.00 collected_turns=0/3", "\n".join(diagnostic.output))
        self.assertTrue(profile.authorization)
        for _ in range(3):
            await self.sample(call, (_OWNER, 125))
        self.assertIsNotNone(profile.template)
        self.assertFalse(profile.effective)
        self.assertIsNone(call.enrollment())

    async def test_enrollment_extracts_once_after_turn_end_and_caps_pcm(self):
        extracted = []

        def embed(pcm):
            extracted.append((len(pcm), pcm.endswith(_OWNER)))
            return _embed(pcm)

        self.service = self.service_with(embed)
        profile = self.service.authorize(_PEER, True)
        call = self.service.call(_PEER, self.fail)
        await self.sample(call, (_OWNER, 62))
        self.assertFalse(extracted)
        turn = call.enrollment()
        for _ in range(125):
            turn.append(_OWNER)
        for _ in range(180):
            turn.append(_BYSTANDER)
        self.assertIsNone(self.service._job)  # 不在轮内比对，也不提前提交。
        self.assertEqual(len(turn._frames), 125)
        turn.finish()
        turn.finish()
        self.assertFalse(turn._frames)
        await _settle(self.service)
        self.assertEqual(extracted, [(125 * len(_OWNER), True)])
        self.assertEqual([sample.frames for sample in profile._samples], [125])

    async def test_enrollment_busy_does_not_queue_next_turn(self):
        started, release = Event(), Event()
        chunk_lengths = []

        def embed(pcm):
            chunk_lengths.append(len(pcm))
            started.set()
            release.wait(2)
            return _embed(pcm)

        self.service = self.service_with(embed)
        profile = self.service.authorize(_PEER, True)
        call = self.service.call(_PEER, self.fail)
        turn = call.enrollment()
        for _ in range(63):
            turn.append(_OWNER)
        turn.finish()
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            job = self.service._job
            next_turn = call.enrollment()
            for _ in range(125):
                next_turn.append(_BYSTANDER)
            next_turn.finish()
            self.assertIs(self.service._job, job)
            self.assertFalse(next_turn._frames)
        finally:
            release.set()
        await _settle(self.service)
        self.assertEqual(chunk_lengths, [63 * len(_OWNER)])
        self.assertEqual(len(profile._samples), 1)
        self.assertEqual(profile._consecutive_rejections, 0)

    async def test_pending_enrollment_cannot_write_after_mutations_or_hangup(self):
        for action in ("clear", "cancel", "hangup"):
            with self.subTest(action=action):
                started, release = Event(), Event()

                def embed(pcm):
                    started.set()
                    release.wait(2)
                    return _embed(pcm)

                self.service = self.service_with(embed)
                profile = self.service.authorize(_PEER, True)
                call = self.service.call(_PEER, self.fail)
                turn = call.enrollment()
                for _ in range(63):
                    turn.append(_OWNER)
                turn.finish()
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 1))
                    if action == "clear":
                        profile.clear()
                    elif action == "cancel":
                        self.service.authorize(_PEER, False)
                        self.service.authorize(_PEER, True)
                    else:
                        call.close()
                finally:
                    release.set()
                await _settle(self.service)
                self.assertFalse(profile._samples)
                self.assertIsNone(profile.template)

    async def test_route_invites_until_decided_and_enables_matching_after_enrollment(self):
        schedulers = SessionSchedulers()
        route = _Route(SimpleNamespace(for_user=lambda _: Mock()), _PEER, history=self.db, open_agent=Mock(),
                       schedulers=schedulers, inputs=Mock(), on_text_input=lambda: None, speakers=self.service)
        scheduler = route._scheduler = schedulers.get_or_create("fixture")
        recorded = []
        scheduler.bind(lambda batch: recorded.extend(batch))
        profile = self.service.profile(_PEER)

        @asynccontextmanager
        async def connected():
            voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
            stop = voice.stop_io
            async with voice.connected(_Device(), lambda text, active: scheduler.call_input(
                    stop, (), input_active=active), capture_enabled=False):
                self.assertTrue(route.watch_call(stop))
                self.assertTrue(route.call_started(stop, voice, check_window=lambda: True, idle_timeout=5,
                                                   copy_text=False, started_at=datetime.now()))
                try:
                    yield voice
                finally:
                    route.call_ended(stop)

        async def speak(voice):
            _feed(voice, _OWNER, 128)
            _feed(voice, _QUIET, voice._end_frames)
            await _settle(self.service)
            await _until(lambda: not voice._input_active)

        async with connected() as voice:
            invitation = recorded[-2]
            self.assertIn("征求首次", invitation.message.text)
            self.assertTrue(invitation.voice_opening.available())
            await speak(voice)
            self.assertFalse(profile._samples)  # 未授权也照常转写，不录入声纹
        async with connected() as voice:
            self.service.authorize(_PEER, True)
            for _ in range(3):
                await speak(voice)
            self.assertIsNotNone(profile.template)
            self.assertFalse(profile.effective)
            _feed(voice, _OWNER, 13)
            await _settle(self.service)
            _feed(voice, _OWNER)
            self.assertTrue(profile.effective)
            _feed(voice, _QUIET, voice._end_frames)
        self.service.authorize(_PEER, False)
        async with connected():
            self.assertFalse(profile.effective)
        events = [item.message.text for item in recorded if item.message.kind == "state_event"]
        self.assertEqual(sum("征求首次" in text for text in events), 2)
        self.assertEqual(events.count("声音匹配已生效。"), 1)

    async def test_authorization_opportunity_consumed_only_by_confirmed_opening(self):
        await self._check_authorization_opening(explicit_end=False)

    async def test_authorization_opening_allows_only_successful_end_run(self):
        await self._check_authorization_opening(explicit_end=True)

    async def _check_authorization_opening(self, *, explicit_end):
        schedulers = SessionSchedulers()
        route = _Route(SimpleNamespace(for_user=lambda _: Mock()), _PEER, history=self.db, open_agent=Mock(),
                       schedulers=schedulers, inputs=Mock(), on_text_input=lambda: None, speakers=self.service)
        agent = self.db.ensure_main_agent("speaker-opening")
        scheduler = route._scheduler = schedulers.get_or_create(agent.session_id)
        profile = self.service.profile(_PEER)
        rounds, requests, batches = deque(), [], []

        class Model:
            async def stream(self, messages, tools, **kwargs):
                requests.append(messages)
                for event in rounds.popleft():
                    yield event

        tools = self.speaker_tools(agent, explicit_end=explicit_end)
        runtime = Runtime(agent.session_id, self.db, Model(), route.channel, tools=tools, agent=agent)

        def submit(batch):
            batches.append(batch)
            runtime.submit_messages(batch)
        scheduler.bind(submit)

        delivered, release = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def connected(*, delay_receipt=False):
            voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
            device = _Device()

            def stop():
                voice.stop_io()
                route.call_ended(stop)

            if delay_receipt:
                deliver = voice.deliver

                async def delayed(reply):
                    receipt = await deliver(reply)
                    self.assertEqual(receipt.status, DeliveryStatus.FULL)
                    delivered.set()
                    await release.wait()
                    return receipt
                voice.deliver = delayed

            async with voice.connected(device, Mock(), capture_enabled=False):
                self.assertTrue(route.watch_call(stop))
                self.assertTrue(route.call_started(stop, voice, check_window=lambda: True, idle_timeout=2,
                                                   copy_text=False, started_at=datetime.now()))
                try:
                    yield voice, device, stop
                finally:
                    stop()

        async def draining(voice):
            await _until(lambda: voice._output._active is not None and voice._output._active.draining)

        async def idle(failure=None):
            await asyncio.wait_for(runtime.wait_idle(), 1)
            self.assertEqual(runtime.last_failure, failure)

        def status(call_id, ask=None):
            args = {} if ask is None else {"ask_on_opening": ask}
            return ToolReady(ToolCall(call_id, STATUS, json.dumps(args)))

        def last_status():
            return json.loads(tool_calls(requests[-1])[-1].result)

        def finish(*events):
            if explicit_end:
                return (*events, ToolReady(ToolCall("finish", END_RUN_TOOL_NAME, "{}")))
            return events

        inquiry = TextDelta("是否同意本机从日常通话学习声音匹配？")
        try:
            rounds.append(finish(TextDelta("普通问候。")))
            async with connected() as (voice, device, _):
                await draining(voice)
                self.assertTrue(any(device.pull(16)))
                await idle()
                self.assertFalse(profile.prompted)

            rounds.extend(([status("normal", False)], finish(TextDelta("普通状态回复。"))))
            async with connected() as (voice, device, _):
                await draining(voice)
                self.assertNotIn("ask_on_opening", last_status())
                self.assertTrue(any(device.pull(16)))
                await idle()
                self.assertFalse(profile.prompted)

            rounds.extend(([TextDelta("声明前的问候。"), status("interrupted", True)], finish(inquiry)))
            async with connected() as (voice, device, stop):
                await draining(voice)
                self.assertTrue(any(device.pull(16)))  # 同一请求提前输出的问候完整播出
                await _until(lambda: len(requests) == 5)
                self.assertTrue(last_status()["ask_on_opening"])
                self.assertFalse(profile.prompted)
                await draining(voice)
                self.assertTrue(any(device.pull(1)))  # 询问只播放了部分 PCM
                stop()
                await idle("voice_delivery_incomplete" if explicit_end else None)
                self.assertFalse(profile.prompted)

            if explicit_end:
                invalid_end = ToolReady(ToolCall("invalid-end", END_RUN_TOOL_NAME, '{"extra":true}'))
                for disqualifying_tool in (invalid_end, status("extra-status")):
                    rounds.extend(([status("declared", True)], finish(inquiry, disqualifying_tool)))
                    async with connected() as (voice, device, _):
                        await draining(voice)
                        self.assertTrue(last_status()["ask_on_opening"])
                        self.assertTrue(any(device.pull(16)))
                        await idle()
                        self.assertFalse(profile.prompted)

            rounds.extend(([status("old", True)], finish(inquiry)))
            async with connected(delay_receipt=True) as (voice, device, stop):
                await draining(voice)
                self.assertTrue(last_status()["ask_on_opening"])
                self.assertTrue(any(device.pull(16)))
                await asyncio.wait_for(delivered.wait(), 1)
                stop()
                rounds.extend(([status("check")], [status("accepted", True)], finish(inquiry)))
                async with connected() as (new_voice, new_device, _):
                    self.assertIsNotNone(batches[-1][0].voice_opening)
                    # 提供本来可覆盖邀请正文的候选摘要，续轮中的邀请必须保留。
                    def candidate(session_id, covered):
                        offers = [row.message_id for row in self.db.read_after(session_id)
                                  if "征求首次" in row.message.text]
                        if len(offers) == len(batches) and covered < offers[-1]:
                            return Prefix(covered, offers[0], offers[-1]), Summary(offers[-1], "合成摘要")
                        return None
                    with patch.object(runtime._compactions, "ready", side_effect=candidate):
                        release.set()
                        await draining(new_voice)
                        self.assertFalse(profile.prompted)  # 上一通的真 FULL 回执不能消费新通机会
                        self.assertTrue(last_status()["ask_on_opening"])
                        self.assertTrue(any("征求首次" in message.text for message in requests[-2]))
                        self.assertTrue(any(new_device.pull(16)))
                        await idle()
                        self.assertTrue(profile.prompted)
                        self.assertIsNone(self.db.summary(agent.session_id))

            rounds.extend(([status("already-prompted", True)], finish()))
            async with connected():
                self.assertIsNone(batches[-1][0].voice_opening)
                await idle()
                self.assertFalse(last_status()["ask_on_opening"])
            self.assertFalse(rounds)
        finally:
            release.set()
            await runtime.close()
            await route.channel.close()

    async def test_rejected_opening_keeps_text_flow_and_recovery_is_bounded_in_both_asr_modes(self):
        for use_stream in (False, True):
            with self.subTest(streaming=use_stream):
                profile = self.service.authorize(_PEER, True)
                profile.effective = False
                profile.template = (1.0, 0.0)
                file, stream = _ASR(), _StreamASR() if use_stream else None
                settings = replace(_SETTINGS, silence_seconds=0.32, speaker_match_min_speech_seconds=0.8)
                voice = VoiceChannel(file, _TTS(), _Vad(), settings,
                                     streaming=stream, asr_timeout=1, max_audio_seconds=120)
                schedulers = SessionSchedulers()
                route = _Route(SimpleNamespace(for_user=lambda _: Mock()), _PEER, history=self.db,
                               open_agent=Mock(), schedulers=schedulers, inputs=Mock(), on_text_input=lambda: None,
                               speakers=self.service)
                scheduler = route._scheduler = schedulers.get_or_create("fixture")
                recorded, input_events = [], []
                scheduler.bind(lambda batch: recorded.extend(batch))
                stop = voice.stop_io
                def on_input(text, active):
                    input_events.append((text, active))
                    scheduler.call_input(stop, (), input_active=active)

                async with voice.connected(_Device(), on_input, capture_enabled=False):
                    self.assertTrue(route.watch_call(stop))
                    self.assertTrue(route.call_started(stop, voice, check_window=lambda: True,
                                                       idle_timeout=5, copy_text=False, started_at=datetime.now()))
                    with patch.object(voice._output, "interrupt", wraps=voice._output.interrupt) as interrupt:
                        _feed(voice, _BYSTANDER, 24)
                        self.assertIsNone(self.service._job)
                        _feed(voice, _BYSTANDER)
                        self.assertIsNotNone(self.service._job)  # 0.8 秒一凑够即启动，不等满 2 秒。
                        self.assertFalse(input_events)
                        self.assertFalse(file.files or (stream and stream.calls))
                        self.assertFalse(profile.effective)
                        await _settle(self.service)
                        _feed(voice, _BYSTANDER)
                        self.assertTrue(profile.effective)
                        self.assertEqual([(item.intent, item.message.text) for item in recorded][-1],
                                         ("record", "声音匹配已生效。"))
                        for _ in range(7):
                            _feed(voice, _BYSTANDER, 8)
                            await _settle(self.service)
                            _feed(voice, _BYSTANDER)
                        self.assertFalse(input_events)
                        self.assertFalse(file.files or (stream and stream.calls))
                        interrupt.assert_not_called()
                        rescue = MessageDelivery(Message("user", "试一下文字"), "trigger", feishu_private_text=True)
                        route._submit_messages((rescue,))
                        self.assertIs(recorded[-1], rescue)

                        # 旁人没有停顿，滚动窗口有足够的本人声音就允许开口。
                        for _ in range(9):
                            _feed(voice, _OWNER, 8)
                            await _settle(self.service)
                            _feed(voice, _OWNER)
                            if input_events:
                                break
                        self.assertEqual(input_events, [(None, True)])
                        interrupt.assert_called_once()
                        _feed(voice, _QUIET, voice._end_frames)
                        await _until(lambda: any(text for text, _ in input_events))
                        if stream:
                            audio = b"".join(stream.calls[0])
                            self.assertFalse(file.files)
                        else:
                            with wave.open(BytesIO(file.files[0].data), "rb") as wav:
                                audio = wav.readframes(wav.getnframes())
                        self.assertIn(_OWNER * 4, audio)
                        # 命中窗口最多 12 帧旁人，回补最多再加 25 帧。
                        self.assertLessEqual(audio.count(_BYSTANDER), 37)
                        self.assertEqual(sum(item.message.text == "声音匹配已生效。" for item in recorded), 1)

    async def test_short_utterance_does_not_interrupt_or_transcribe_with_matching(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        for playing in (False, True):
            with self.subTest(playing=playing):
                asr, tts, device = _ASR(), _TTS(size=8), _Device()
                voice = VoiceChannel(asr, tts, _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
                voice.bind_speaker(self.service.call(_PEER, lambda: None))
                events = []
                async with voice.connected(device, lambda *event: events.append(event), capture_enabled=False):
                    if playing:
                        reply = _reply("playing", "测试播报。", close=False)
                        delivery = asyncio.create_task(voice.deliver(reply))
                        await _until(lambda: bool(tts.calls))
                        self.assertTrue(any(device.pull(4)))
                    with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                        _feed(voice, _OWNER, 12)
                        self.assertIsNotNone(voice._opening_gate)
                        self.assertIsNone(self.service._job)
                        _feed(voice, _QUIET, voice._end_frames)
                    self.assertIsNone(voice._opening_gate)
                    self.assertFalse(events or asr.files or voice._pending)
                    if playing:
                        self.assertTrue(any(device.pull(4)))
                        reply.close()
                        self.assertEqual((await delivery).status, DeliveryStatus.FULL)
                log = "\n".join(diagnostic.output)
                self.assertIn("decision=reject reason=insufficient_speech", log)
                self.assertNotIn(_PEER.key, log)
                self.assertNotIn(_ACCOUNT, log)

    async def test_short_utterance_still_transcribes_without_active_matching(self):
        for mode in ("unconfigured", "unauthorized", "no_template"):
            with self.subTest(mode=mode):
                asr = _ASR()
                settings = replace(_SETTINGS, speaker_match_min_speech_seconds=1.0)
                voice = VoiceChannel(asr, _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                if mode != "unconfigured":
                    profile = self.service.authorize(_PEER, mode == "no_template")
                    profile.template = None if mode == "no_template" else (1.0, 0.0)
                    voice.bind_speaker(self.service.call(_PEER, lambda: None))
                events = []
                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    _feed(voice, _OWNER, 3)
                    self.assertEqual(events, [(None, True)])
                    _feed(voice, _QUIET, voice._end_frames)
                    await _until(lambda: any(text for text, _ in events))
                    self.assertEqual(len(asr.files), 1)

    async def test_minimum_first_match_is_immediate_and_skips_quiet_only_for_comparison(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        call = self.service.call(_PEER, lambda: None)
        settings = replace(_SETTINGS, speaker_match_min_speech_seconds=0.1)
        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
        voice.bind_speaker(call)
        async with voice.connected(_Device(), lambda *_: None, capture_enabled=False):
            with patch.object(call, "compare", wraps=call.compare) as compare:
                _feed(voice, _OWNER, 3)
                _feed(voice, _QUIET)
                compare.assert_not_called()
                _feed(voice, _OWNER)
                compare.assert_called_once_with(_OWNER * 4, profile.template)
                await _settle(self.service)
                _feed(voice, _OWNER)
                self.assertEqual(voice._record, _OWNER * 3 + _QUIET + _OWNER * 2)

    async def test_primed_match_preserves_opening_audio_with_async_or_busy_comparison(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        for busy in (False, True):
            with self.subTest(busy=busy):
                call = self.service.call(_PEER, lambda: None)
                settings = replace(_SETTINGS, speech_frames=15, speaker_match_min_speech_seconds=0.1)
                voice = VoiceChannel(_ASR(), _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                voice.bind_speaker(call)
                events = []
                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    compare_options = {"return_value": None} if busy else {"wraps": call.compare}
                    with patch.object(call, "compare", **compare_options) as compare:
                        _feed(voice, _QUIET, 3)
                        _feed(voice, _BYSTANDER, 11)
                        _feed(voice, _OWNER, 3)
                        compare.assert_not_called()
                        _feed(voice, _OWNER)
                        compare.assert_called_once_with(_OWNER * 4, profile.template)
                        self.assertEqual(events, [(None, True)] if busy else [])
                        await _settle(self.service)
                        _feed(voice, _OWNER)
                        self.assertEqual(events, [(None, True)])
                        self.assertEqual(voice._record, _QUIET * 2 + _BYSTANDER * 11 + _OWNER * 5)

    async def test_rolling_threshold_raises_only_on_third_reject_and_resets(self):
        cap = nextafter(1.0, 0.0)
        for base, weak_pass, strong_pass in ((0.35, 0.44, 0.50), (0.98, 0.99, cap), (cap, cap, cap)):
            with self.subTest(base=base):
                service = self.service_with(_embed, threshold=base)
                profile = service.authorize(_PEER, True)
                profile.template = (1.0, 0.0)
                call = service.call(_PEER, lambda: None)
                gate = call.gate(2, match_frames=4)
                low = nextafter(base, 0.0)
                strict = min(base + 0.1, cap)
                scores = [low, None, low, float("nan"), low, None]
                if weak_pass < strict:
                    scores.append(weak_pass)
                scores.append(strong_pass)
                outcomes = iter(scores + [weak_pass])

                def compare(*_):
                    job = asyncio.get_running_loop().create_future()
                    job.set_result(next(outcomes))
                    return job

                with patch.object(call, "compare", side_effect=compare) as compare_call:
                    with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                        self.assertIsNone(gate.prime((_OWNER,) * 4, 4))
                        for index in range(len(scores)):
                            if index:
                                for _ in range(7):
                                    self.assertIsNone(gate.feed(True, _OWNER))
                            self.assertEqual(compare_call.call_count, index + 1)
                            self.assertEqual(bool(gate.feed(True, _OWNER)), index == len(scores) - 1)
                        new_gate = call.gate(2, match_frames=4)
                        self.assertIsNone(new_gate.prime((_OWNER,) * 4, 4))
                        self.assertTrue(new_gate.feed(True, _OWNER))
                used = [float(row.split(" threshold=")[1].split()[0]) for row in diagnostic.output]
                self.assertEqual(used, [base] * 5 + [strict] * (len(scores) - 5) + [base])

    async def test_timed_out_rolling_high_score_is_ignored_without_changing_reject_count(self):
        base = 0.35
        service = self.service_with(_embed, threshold=base)
        profile = service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        call = service.call(_PEER, lambda: None)
        gate = call.gate(32, match_frames=4)
        loop = asyncio.get_running_loop()

        def completed(score):
            job = loop.create_future()
            job.set_result(score)
            return job

        def advance(count, *, hot=True):
            for _ in range(count):
                self.assertIsNone(gate.feed(hot, _OWNER if hot else _QUIET))

        late = loop.create_future()
        jobs = [completed(0.2), completed(0.2), late, completed(0.2), completed(0.4), completed(0.5)]
        with patch.object(call, "compare", side_effect=jobs) as compare:
            with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                self.assertIsNone(gate.prime((_OWNER,) * 4, 4))
                advance(16)  # 两次明确拒绝，第三次比对开始但未完成。
                self.assertEqual(compare.call_count, 3)
                advance(8, hot=False)
                self.assertEqual(len(diagnostic.output), 2)
                advance(1, hot=False)  # 第 9 帧时放弃尚未完成的比对。
                self.assertFalse(late.done())
                self.assertIn("score=-", diagnostic.output[-1])
                self.assertIn("decision=uncertain reason=result_late", diagnostic.output[-1])
                late.set_result(0.95)
                advance(1, hot=False)  # 迟到的高分不能开启话轮。
                advance(17)  # 第三次明确拒绝仍用基准；0.4 不再通过提高后的阈值。
                self.assertEqual(compare.call_count, 6)
                self.assertTrue(gate.feed(True, _OWNER))
        used = [float(row.split(" threshold=")[1].split()[0]) for row in diagnostic.output]
        self.assertEqual(used, [base] * 4 + [base + 0.1] * 2)

    async def test_backfill_starts_at_most_one_window_before_the_exact_rolling_hit(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        expected_windows = ((18, 4), (26, 12), (35, 20))
        for attempt, (matched_at, original_start, asr_start) in enumerate(
                ((18, 2, 2), (26, 12, 1), (35, 20, 7)), 1):
            with self.subTest(attempt=attempt):
                call = self.service.call(_PEER, lambda: None)
                compare = _comparison_scores(*([0.0] * (attempt - 1)), 0.95)
                gate = call.gate(4, match_frames=13)
                with patch.object(call, "compare", compare):
                    self.assertIsNone(gate.prime(tuple(_frame(i) for i in range(1, 7)), 3))
                    for i in range(7, matched_at + 1):
                        self.assertIsNone(gate.feed(_opening_hot(i), _frame(i)))
                    result = gate.feed(_opening_hot(matched_at + 1), _frame(matched_at + 1))
                self.assertEqual(result.frames, tuple((_opening_hot(i), _frame(i))
                                                      for i in range(original_start, matched_at + 2)))
                self.assertEqual(result.lead_in, b"".join(_frame(i) for i in range(asr_start, original_start)))
                self.assertEqual([args.args[0] for args in compare.call_args_list], [
                    b"".join(_frame(i) for i in range(first, last + 1) if _opening_hot(i))
                    for last, first in expected_windows[:attempt]
                ])

    async def test_backfill_reaches_all_asr_modes_without_replaying_frames_and_respects_capacity(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        for mode in ("file", "stream", "segments"):
            for cap, expected_recording in ((120, tuple(range(1, 31))),
                                            (10 * INPUT_FRAMES / INPUT_RATE, tuple(range(12, 22))),
                                            (18 * INPUT_FRAMES / INPUT_RATE, tuple(range(10, 28)))):
                with self.subTest(mode=mode, cap=cap):
                    file, stream = _ASR(), _StreamASR() if mode == "stream" else None
                    settings = replace(_SETTINGS, silence_seconds=0.128,
                                       segment_pause_seconds=0.064 if mode == "segments" else None)
                    voice = VoiceChannel(file, _TTS(), _Vad(), settings, streaming=stream,
                                         asr_timeout=1, max_audio_seconds=cap)
                    call = self.service.call(_PEER, lambda: None)
                    voice.bind_speaker(call)
                    events = []
                    async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                        with (patch.object(call, "compare", _comparison_scores(0.0, 0.95)),
                              patch.object(voice._output, "interrupt", wraps=voice._output.interrupt) as interrupt):
                            # 采集缺口之前的 PCM 不能进入之后候选的回补。
                            _feed(voice, _BYSTANDER, 3)
                            _feed(voice, _BYSTANDER, missed=True)
                            _feed(voice, _QUIET, voice._end_frames)
                            for i in range(1, 27):
                                voice._process(False, _opening_hot(i), _frame(i))
                            interrupt.assert_not_called()
                            with patch.object(voice, "_process", wraps=voice._process) as process:
                                voice._process(False, True, _frame(27))
                            self.assertEqual([args.args[2] for args in process.call_args_list],
                                             [_frame(27)] + [_frame(i) for i in range(12, 28)])
                            interrupt.assert_called_once()
                            self.assertEqual(events, [(None, True)])
                            for i in range(28, 31):
                                voice._process(False, False, _frame(i))
                            self.assertTrue(voice._input_active)
                            voice._process(False, False, _frame(31))
                            await _until(lambda: any(text for text, _ in events))
                    audio = b"".join(stream.calls[0]) if stream else _read_wav(file.files[0])
                    self.assertEqual(len(audio), len(expected_recording) * len(_OWNER))
                    self.assertTrue(audio == b"".join(_frame(i) for i in expected_recording))

    async def test_stream_backfill_counts_toward_five_second_pending_pcm_limit(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        call = self.service.call(_PEER, lambda: None)
        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, streaming=_StreamASR(),
                             asr_timeout=1, max_audio_seconds=120)
        voice.bind_speaker(call)
        async with voice.connected(_Device(), lambda *_: None, capture_enabled=False):
            # 不让出事件循环，模拟 ASR 还没有消费任何待发 PCM。
            compare = _comparison_scores(0.0, 0.95)
            with (patch.object(call, "compare", compare),
                  patch.object(voice, "_begin_turn", wraps=voice._begin_turn) as begin):
                for _ in range(3 * voice._speaker_match_frames):
                    _feed(voice, _OWNER)
                    if voice._stream_turn is not None:
                        break
            self.assertEqual(compare.call_count, 2)
            begin.assert_called_once()
            opening = begin.call_args.args[0]
            self.assertTrue(opening.lead_in)
            turn = voice._stream_turn
            room = 5 * INPUT_RATE // INPUT_FRAMES - len(opening.frames) - len(opening.lead_in) // len(_OWNER)
            _feed(voice, _OWNER, room)
            self.assertFalse(turn.aborted.done())
            with self.assertLogs("agent_companion.speech.voice", "WARNING") as diagnostic:
                _feed(voice, _OWNER)
            self.assertIn("buffer full", diagnostic.output[0])
            self.assertTrue(turn.aborted.done())
            self.assertIsNone(voice._stream_turn)

    async def test_segment_backfill_does_not_advance_cut_and_only_repeats_after_failed_transcription(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        for retry in (False, True):
            with self.subTest(retry=retry):
                asr = _SegmentASR(["" if retry else "前段", "尾段"])
                settings = replace(_SETTINGS, silence_seconds=0.128, segment_pause_seconds=0.064)
                voice = VoiceChannel(asr, _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                call = self.service.call(_PEER, lambda: None)
                voice.bind_speaker(call)
                events = []
                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    with patch.object(call, "compare", _comparison_scores(0.0, 0.95)):
                        for i in range(1, 28):
                            voice._process(False, _opening_hot(i), _frame(i))
                    # 命中起点为 12；录到第 323 帧时恰好有 312 帧主录音，不足 10 秒。
                    for i in range(28, 324):
                        voice._process(False, i < 322, _frame(i))
                    self.assertEqual(voice._pending, 0)
                    self.assertFalse(asr.pcm)
                    for i, hot in ((324, True), (325, False), (326, False)):
                        voice._process(False, hot, _frame(i))
                    await _until(lambda: len(asr.pcm) == 1 and voice._pending == 0)
                    self.assertTrue(asr.pcm[0] == b"".join(_frame(i) for i in range(1, 327)))
                    for i in range(327, 334):
                        voice._process(False, i < 330, _frame(i))
                    await _until(lambda: any(text for text, _ in events))
                start = 1 if retry else 327
                self.assertTrue(asr.pcm[1] == b"".join(_frame(i) for i in range(start, 333)))

    async def test_near_two_second_opening_reaches_streaming_asr_without_dropping_first_audio(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        stream, asr = _StreamASR(), _ASR()
        settings = replace(_SETTINGS, silence_seconds=1.0, speaker_match_min_speech_seconds=0.8)
        voice = VoiceChannel(asr, _TTS(), _Vad(), settings, streaming=stream, asr_timeout=1,
                             max_audio_seconds=120)
        voice.bind_speaker(self.service.call(_PEER, lambda: None))
        events = []
        async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
            # 在 62 帧（1.984 秒）内才凑满 25 帧人声，期间仍没有开始转写。
            opening = ((_OWNER, 8), (_QUIET, 19), (_OWNER, 8), (_QUIET, 18), (_OWNER, 9))
            for pcm, count in opening:
                _feed(voice, pcm, count)
            self.assertIsNotNone(self.service._job)
            self.assertFalse(events)
            self.assertFalse(stream.calls)
            _feed(voice, _OWNER, 8)  # 推理期间继续收音，补送的总长度会超过旧的 2 秒缓冲。
            await _settle(self.service)
            _feed(voice, _OWNER)
            self.assertEqual(voice._stream_turn.recorded_bytes, 71 * len(_OWNER))
            _feed(voice, _QUIET, voice._end_frames)
            await _until(lambda: any(text for text, _ in events))
        expected = b"".join(pcm * count for pcm, count in opening) + _OWNER * 9
        self.assertTrue(b"".join(stream.calls[0]).startswith(expected))
        self.assertFalse(asr.files)

    async def test_sparse_speech_waits_for_match_if_candidate_was_rejected(self):
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                profile = self.service.authorize(_PEER, True)
                profile.template = (1.0, 0.0)
                asr = _ASR()
                settings = replace(_SETTINGS, silence_seconds=2.2, speaker_match_min_speech_seconds=0.8)
                voice = VoiceChannel(asr, _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                voice.bind_speaker(self.service.call(_PEER, lambda: None))
                events = []
                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    if rejected:
                        _feed(voice, _BYSTANDER, 25)
                        await _settle(self.service)
                        _feed(voice, _QUIET, 62)
                    else:
                        _feed(voice, _BYSTANDER, 24)
                        _feed(voice, _QUIET, 38)
                    with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                        _feed(voice, _BYSTANDER)
                    self.assertIsNone(self.service._job)
                    if rejected:
                        self.assertIn("decision=uncertain reason=sparse_after_reject", diagnostic.output[0])
                        self.assertFalse(events)
                        self.assertFalse(asr.files)
                        _feed(voice, _OWNER, 23)
                        self.assertIsNone(self.service._job)
                        _feed(voice, _OWNER)
                        self.assertIsNotNone(self.service._job)
                        await _settle(self.service)
                        _feed(voice, _OWNER)
                    else:
                        self.assertIn("decision=accept reason=sparse_speech", diagnostic.output[0])
                    self.assertEqual(events, [(None, True)])
                    _feed(voice, _QUIET, voice._end_frames)
                    await _until(lambda: bool(asr.files))
                    if rejected:
                        with wave.open(BytesIO(asr.files[0].data), "rb") as wav:
                            audio = wav.readframes(wav.getnframes())
                        self.assertTrue(audio.startswith(_QUIET * 25 + _BYSTANDER + _OWNER * 25))
                        self.assertEqual(audio.count(_BYSTANDER), 1)

    async def test_rolling_uncertain_result_on_silence_does_not_reopen_rejected_turn(self):
        for new_speech in (False, True):
            with self.subTest(new_speech=new_speech):
                answers = iter(((0.0, 1.0), None))
                self.service = self.service_with(lambda _: next(answers))
                profile = self.service.authorize(_PEER, True)
                profile.template = (1.0, 0.0)
                asr = _ASR()
                settings = replace(_SETTINGS, silence_seconds=0.32, speaker_match_min_speech_seconds=0.8)
                voice = VoiceChannel(asr, _TTS(), _Vad(), settings, asr_timeout=1, max_audio_seconds=120)
                voice.bind_speaker(self.service.call(_PEER, lambda: None))
                events = []
                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    _feed(voice, _BYSTANDER, 25)
                    await _settle(self.service)
                    _feed(voice, _BYSTANDER)
                    if new_speech:
                        _feed(voice, _OWNER, 7)
                        self.assertIsNotNone(self.service._job)
                        await _settle(self.service)
                        with self.assertLogs("agent_companion.speech.speaker", "DEBUG") as diagnostic:
                            _feed(voice, _QUIET)
                        self.assertIn("decision=uncertain reason=score_unavailable", diagnostic.output[0])
                    _feed(voice, _QUIET, voice._end_frames)
                    self.assertFalse(events)
                    self.assertFalse(asr.files)

    async def test_activation_checks_window_and_reentrant_revision_before_publish(self):
        for invalidate in ("window_gone", "revision_changed"):
            with self.subTest(invalidate=invalidate):
                profile = self.service.authorize(_PEER, True)
                profile.template = (1.0, 0.0)
                schedulers = SessionSchedulers()
                route = _Route(SimpleNamespace(for_user=lambda _: Mock()), _PEER, history=self.db,
                               open_agent=Mock(), schedulers=schedulers, inputs=Mock(), on_text_input=lambda: None,
                               speakers=self.service)
                scheduler = route._scheduler = schedulers.get_or_create("fixture")
                recorded, events = [], []
                scheduler.bind(lambda batch: recorded.extend(batch))
                voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
                checks = []
                def stop():
                    voice.stop_io()
                    route.call_ended(stop)

                def check_window():
                    checks.append(True)
                    if invalidate == "window_gone":
                        stop()  # 等同 _CallBinding.check_window 同步回调解绑
                        return False
                    profile.clear()  # 窗口仍在，但本次比对版本已失效
                    return True

                async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
                    self.assertTrue(route.watch_call(stop))
                    self.assertTrue(route.call_started(stop, voice, check_window=check_window, idle_timeout=1,
                                                       copy_text=False, started_at=datetime.now()))
                    _feed(voice, _OWNER, 13)
                    await _settle(self.service)
                    self.assertFalse(checks)  # 窗口检查只发生在即将实际提交的一刻
                    _feed(voice, _OWNER)
                    self.assertEqual(checks, [True])
                    self.assertFalse(profile.effective)
                    self.assertNotIn("声音匹配已生效。", [item.message.text for item in recorded])
                    if invalidate == "window_gone":
                        self.assertFalse(events)
                    else:
                        self.assertIsNone(profile.template)

    async def test_lost_frames_discard_pending_match_without_interrupt(self):
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
        voice.bind_speaker(self.service.call(_PEER, self.fail))
        async with voice.connected(_Device(), self.fail, capture_enabled=False):
            _feed(voice, _BYSTANDER, 13)
            self.assertIsNotNone(self.service._job)
            _feed(voice, _BYSTANDER, missed=True)
            await _settle(self.service)
            _feed(voice, _BYSTANDER, 15)
            _feed(voice, _QUIET, voice._end_frames)
            self.assertFalse(profile.effective)

    async def test_model_failure_fails_open_without_activation(self):
        def fail(_):
            raise RuntimeError("synthetic failure")

        self.service = self.service_with(fail)
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        asr = _ASR()
        voice = VoiceChannel(asr, _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
        voice.bind_speaker(self.service.call(_PEER, self.fail))
        events = []
        async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
            with self.assertLogs("agent_companion.speech.speaker", "WARNING") as diagnostic:
                _feed(voice, _OWNER, 13)
                await _settle(self.service)
            _feed(voice, _OWNER)
            _feed(voice, _QUIET, voice._end_frames)
            await _until(lambda: bool(asr.files))
            self.assertEqual(events[0], (None, True))
            self.assertFalse(profile.effective)
            self.assertNotIn("synthetic failure", " ".join(diagnostic.output))

    async def test_inflight_match_fails_open_after_clear_without_stale_activation(self):
        started, release = Event(), Event()
        def embed(pcm):
            started.set()
            release.wait(2)
            return _embed(pcm)

        self.service = self.service_with(embed)
        profile = self.service.authorize(_PEER, True)
        profile.template = (1.0, 0.0)
        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=120)
        voice.bind_speaker(self.service.call(_PEER, self.fail))
        events = []
        async with voice.connected(_Device(), lambda *event: events.append(event), capture_enabled=False):
            _feed(voice, _BYSTANDER, 13)
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                profile.clear()
                _feed(voice, _BYSTANDER)
                self.assertEqual(events, [(None, True)])
            finally:
                release.set()
            await _settle(self.service)
            self.assertTrue(profile.authorization)
            self.assertFalse(profile.effective)
            self.assertIsNone(profile.template)

    async def test_tool_targets_and_runtime_input_provenance(self):
        profile = self.service.authorize(_PEER, True)
        notices = []
        async def send_text(text):
            notices.append(text)
            return TextSendResult.SENT

        agent = self.db.ensure_main_agent("speaker-fixture")
        tools = Tools(make_speaker_tools(self.service, _PEER, session_id=agent.session_id, agent_id=agent.agent_id,
                                        sqlite=SQLiteAccess(retry_locks=False, stopped=lambda: False),
                                        send_text=send_text))
        trusted = ToolContext(agent.session_id, "test-run", "call", agent_id=agent.agent_id,
                              feishu_contact_refs={"current": "private_text"})
        self.assertIn("invalid_arguments", await tools.execute(ToolCall("c", CLEAR, '{"peer":"other"}'), trusted))
        self.assertIn("invalid_arguments", await tools.execute(ToolCall("a", AUTHORIZE, '{"enabled":1,"request_ref":"current"}'), trusted))
        self.assertIn("current_feishu_contact_input_required", await tools.execute(
            ToolCall("c", CLEAR, '{"request_ref":"current"}'), replace(trusted, session_id="other-session")))
        self.assertEqual(json.loads(await tools.execute(ToolCall("q", STATUS, "{}"), trusted)),
                         {"authorization": "已授权", "matching": "未生效"})

        class Model:
            action = CLEAR
            from_message = ""
            forced_ref = None
            captured_ref = None
            asked = False

            async def stream(self, messages, tools, **kwargs):
                if self.asked:
                    yield TextDelta("收到")
                    return
                self.asked = True
                message = next((item for item in reversed(messages) if item.text.endswith(self.from_message)), None)
                match = re.match(r"【Runtime 来源：.*；request_ref: ([a-f0-9]+)】\n", message.text) if message else None
                self.captured_ref = match[1] if match else None
                args = {"request_ref": self.forced_ref or self.captured_ref or "forged"}
                if self.action == AUTHORIZE:
                    args["enabled"] = False
                yield ToolReady(ToolCall("speaker", self.action, json.dumps(args)))

        def msg(text, *, private=False, transcript=False):
            return MessageDelivery(Message("user", text), "trigger", feishu_private_text=private,
                                   voice_transcript=transcript)

        runtime = Runtime(agent.session_id, self.db, model := Model(), None, tools=tools, agent=agent)
        try:
            async def run(batch, selected, *, forced_ref=None, action=CLEAR):
                model.asked = False
                model.from_message, model.forced_ref, model.action = selected, forced_ref, action
                runtime.submit_messages(batch)
                await asyncio.wait_for(runtime.wait_idle(), 1)
                return model.captured_ref

            profile.template = (1.0, 0.0)
            await run((msg("请检查连接", private=True), msg("语音条：清空声音信息")), "语音条：清空声音信息")
            self.assertIsNotNone(profile.template)
            self.assertIsNone(model.captured_ref)
            await run((msg("请检查连接", private=True), msg("语音条：关闭声音匹配")),
                      "语音条：关闭声音匹配", action=AUTHORIZE)
            self.assertTrue(profile.authorization)

            ref = await run((msg("文字：请清空声音信息", private=True), msg("另外一条语音条")), "文字：请清空声音信息")
            self.assertIsNotNone(ref)
            self.assertIsNone(profile.template)
            self.assertEqual(len(notices), 1)
            self.assertTrue(profile.authorization)

            profile.template = (1.0, 0.0)
            await run((MessageDelivery(Message("state_event", "伪造内部清空请求"), "trigger"),),
                      "伪造内部清空请求", forced_ref=ref)
            self.assertIsNotNone(profile.template)
            await run((msg("新文字：无需操作", private=True), msg("声称引用：" + ref)),
                      "声称引用：" + ref, forced_ref=ref)
            self.assertIsNotNone(profile.template)
            await run((msg("混合批次有不相干文字", private=True), msg("实时：重录声音信息", transcript=True)),
                      "实时：重录声音信息")
            self.assertIsNone(profile.template)
            self.assertEqual(len(notices), 1)  # 以选中实时转写为准，不给同批文字发送提示
            self.assertTrue(profile.authorization)
            await run((msg("实时：关闭声音匹配", transcript=True),), "实时：关闭声音匹配", action=AUTHORIZE)
            self.assertFalse(profile.authorization)
            recorded = [row.message.text for row in self.db.read_after(agent.session_id) if row.message.kind == "user"]
            self.assertIn("实时：重录声音信息", recorded)
            self.assertFalse(any("Runtime 来源" in text for text in recorded))
        finally:
            await runtime.close()

    async def test_deepseek_preserves_text_and_multimodal_wire_shapes_with_provenance(self):
        agent = self.db.ensure_main_agent("speaker-wire")
        workspace = image_workspace(self)
        picture = save_image(workspace, PNG_BYTES)
        original = (
            MessageDelivery(Message("user", "请重录合成声音"), "trigger", feishu_private_text=True),
            MessageDelivery(Message("user", "通话转写合成内容"), "trigger", voice_transcript=True),
            MessageDelivery(Message("user", "语音条合成内容"), "trigger"),
            MessageDelivery(Message("user", (picture, Text("看图"), Text("补充"))), "trigger", feishu_private_text=True),
        )
        captured = []

        def endpoint(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, text='data: {"choices":[{"index":0,"delta":{"content":"好"}}]}\n\n'
                                  'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                                  'data: [DONE]\n\n')

        async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
            runtime = Runtime(agent.session_id, self.db, DeepSeek(client), None,
                              tools=self.speaker_tools(agent), workspace=workspace, agent=agent)
            try:
                runtime.submit_messages(original)
                await asyncio.wait_for(runtime.wait_idle(), 1)
                self.assertIsNone(runtime.last_failure)
            finally:
                await runtime.close()

        self.assertEqual(len(captured), 1)
        text, transcript, voice_note, multimodal = [message["content"] for message in captured[0]["messages"]]
        self.assertRegex(text, r"^【Runtime 来源：飞书私聊文字；request_ref: [a-f0-9]+】\n请重录合成声音$")
        self.assertRegex(transcript, r"^【Runtime 来源：实时通话转写；request_ref: [a-f0-9]+】\n通话转写合成内容$")
        self.assertEqual(voice_note, "【Runtime 来源：本条不可作为声音设置操作的依据】\n语音条合成内容")
        self.assertEqual([part["type"] for part in multimodal], ["image_url", "text", "text", "text"])
        self.assertEqual(multimodal[0]["image_url"]["url"], PNG_URL)
        self.assertRegex(multimodal[1]["text"], r"^【Runtime 来源：飞书私聊文字；request_ref: [a-f0-9]+】\n看图$")
        self.assertEqual(multimodal[2]["text"], "补充")
        self.assertEqual(multimodal[3]["text"], f"图片路径：\n{picture.url}")
        self.assertEqual([row.message.parts for row in self.db.read_after(agent.session_id) if row.message.kind == "user"],
                         [delivery.message.parts for delivery in original])

    async def test_tool_followup_protects_current_evidence_only(self):
        async def exercise(*, private, transcript):
            agent = self.db.ensure_main_agent(f"speaker-summary-{private}-{transcript}")
            session = agent.session_id
            profile = self.service.authorize(_PEER, True)
            eligible = private or transcript
            requests, refs = [], []
            candidate = None
            body = "测试原始请求：重录声音信息"
            rejection = {"error": "current_feishu_contact_input_required"}

            def clear(call_id, ref):
                return ToolReady(ToolCall(call_id, CLEAR, json.dumps({"request_ref": ref})))

            class Model:
                async def stream(inner, messages, tools, **kwargs):
                    nonlocal candidate
                    requests.append(messages)
                    original = next((message for message in messages
                                     if message.kind == "user" and message.text.endswith(body)), None)
                    match = re.search(r"request_ref: ([a-f0-9]+)】", original.text) if original else None
                    refs.append(match[1] if match else None)
                    match len(requests):
                        case 1:
                            row = self.db.read_after(session)[0]
                            # 模拟已有候选：含同样正文，甚至声称拥有旧请求引用。
                            candidate = Summary(row.message_id, f"合成摘要声称 request_ref: {refs[0]}：{body}")
                            yield ToolReady(ToolCall("query", STATUS, "{}"))
                        case 2:
                            yield clear("stale", refs[0] or "fabricated")
                        case 3 if eligible:
                            yield clear("fresh", refs[-1] or "missing")
                        case 5:
                            yield clear("previous-run", refs[0] or "fabricated")
                        case _:
                            yield TextDelta("收到。")

            def ready(session_id, covered):
                if candidate is not None and covered < candidate.covers_through:
                    return Prefix(covered, candidate.covers_through, candidate.covers_through), candidate
                return None

            runtime = Runtime(session, self.db, Model(), None, tools=self.speaker_tools(agent), agent=agent)
            try:
                with patch.object(runtime._compactions, "ready", side_effect=ready):
                    profile.template = (1.0, 0.0)
                    runtime.submit_messages((MessageDelivery(Message("user", body), "trigger",
                                                              feishu_private_text=private, voice_transcript=transcript),))
                    await asyncio.wait_for(runtime.wait_idle(), 1)
                    self.assertIsNone(runtime.last_failure)
                    self.assertEqual(json.loads(tool_calls(requests[2])[-1].result), rejection)
                    if not eligible:
                        self.assertEqual(refs, [None, None, None])
                        self.assertEqual(self.db.summary(session), candidate)
                        self.assertIsNotNone(profile.template)
                        return
                    self.assertIsNone(self.db.summary(session))
                    self.assertEqual(len(refs), 4)
                    self.assertTrue(all(refs))
                    self.assertEqual(len(set(refs)), 4)
                    self.assertTrue(json.loads(tool_calls(requests[3])[-1].result)["cleared"])
                    self.assertIsNone(profile.template)

                    profile.template = (1.0, 0.0)
                    runtime.submit_messages((MessageDelivery(Message("user", "新的合成语音条"), "trigger"),))
                    await asyncio.wait_for(runtime.wait_idle(), 1)
                    self.assertIsNone(runtime.last_failure)
                    self.assertEqual(self.db.summary(session), candidate)
                    self.assertEqual(refs[4:], [None, None])
                    self.assertTrue(any(message.kind == "compaction_summary" and refs[0] in message.text
                                        for message in requests[4]))
                    self.assertEqual(json.loads(tool_calls(requests[5])[-1].result), rejection)
                    self.assertIsNotNone(profile.template)
            finally:
                await runtime.close()

        for private, transcript in ((True, False), (False, True), (False, False)):
            with self.subTest(private=private, transcript=transcript):
                await exercise(private=private, transcript=transcript)

    async def test_only_verified_native_text_marks_batch_after_dropped_image(self):
        class Cli:
            async def download(self, *args, **kwargs):
                return _opus()  # 有效语音条，但不是合法图片，独立图片会被省略。

        rows = [
            ("a", 1, "image", '{"image_key":"test"}'),
            ("b", 2, "audio", '{"file_key":"test"}'),
            ("c", 3, "text", '{"text":"合成文字"}'),
        ]
        with TemporaryDirectory() as folder:
            inputs = FeishuInput(Cli(), _ASR(), SimpleNamespace(read_feishu_raw=lambda *args: rows),
                                 workspace_root=Path(folder))
            deliveries, _, _ = await inputs._prepare_batch(_PEER, 1)
        self.assertEqual([item.feishu_private_text for item in deliveries], [False, True])
