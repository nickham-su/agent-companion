import asyncio
from dataclasses import replace
from time import monotonic
import unittest
from unittest.mock import patch

from agent_companion.models.decision import DecisionResult
from agent_companion.speech.asr import AsrError, TranscriptSnapshot
from agent_companion.speech.bailian_asr import BailianASR
from agent_companion.speech.bailian_ws import BailianConnection
from agent_companion.speech.speaker import OpeningAudio
from agent_companion.speech.voice import VoiceChannel

from test_bailian_speech import _Socket, _using_socket
from test_voice import _ASR, _HOT, _QUIET, _SETTINGS, _TTS, _Vad, _until
from test_voice_stream import _StreamASR


class _Model:
    def __init__(self, choice="done", probability=0.98, *, failure=None, late=False):
        self.choice, self.probability, self.failure, self.late = choice, probability, failure, late
        self.calls = []
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def classify(self, **request):
        self.calls.append(request)
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            if not self.late:
                raise
            await self.release.wait()
        if self.failure:
            raise self.failure
        # 附带置信度故意不同于类别概率。
        return DecisionResult(self.choice, {self.choice: self.probability}, 0.41)


class VoiceEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def _channel(self, model, *, maximum=120, snapshots=None):
        if snapshots is None:
            async def snapshots(*_):
                self.fail("测试直接注入合成快照")

        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), replace(_SETTINGS, silence_seconds=1.0),
                             asr_timeout=1, max_audio_seconds=maximum, streaming=_StreamASR(),
                             streaming_snapshots=snapshots, decision=model)
        voice._capture.enable()
        self.addAsyncCleanup(self._stop, voice)
        return voice

    async def _stop(self, voice):
        voice.stop_io()
        worker = voice._endpoint._worker
        if worker is not None:
            await asyncio.wait((worker,), timeout=1)

    @staticmethod
    def _queue(voice, count, *, hot=False, gap=False):
        for _ in range(count):
            voice._capture.push(memoryview(_HOT if hot else _QUIET), overflow=gap)

    @staticmethod
    def _batch(voice):
        voice._consume_capture_batch(voice._detect(voice._capture.drain()))

    def _frames(self, voice, count, *, hot=False, gap=False):
        while count:
            frames = min(count, 8)
            self._queue(voice, frames, hot=hot, gap=gap)
            self._batch(voice)
            count -= frames

    @staticmethod
    def _snapshot(voice, text="合成话轮", *, end="covered", begin=None):
        if end == "covered":
            end = voice._stream_turn.recorded_bytes // 32
        voice._endpoint.update(TranscriptSnapshot(text, end, begin))

    async def _request(self, voice, model, *, end="covered", begin=None, text="合成话轮", count=1):
        self._snapshot(voice, text, end=end, begin=begin)
        self._frames(voice, 10)
        self.assertEqual(len(model.calls), count - 1)
        self._frames(voice, 1)
        await _until(lambda: len(model.calls) == count)

    async def _ready(self, voice, model):
        model.release.set()
        await _until(lambda: voice._endpoint._worker is not None and voice._endpoint._worker.done())

    async def test_latency_separates_snapshot_wait_scheduling_model_review_and_asr_finish(self):
        callbacks = []

        async def snapshots(frames, emit, _):
            await anext(frames)
            callbacks.append(emit)
            async for _ in frames:
                pass
            return "合成终稿"

        model = _Model()
        now = 100.0
        with (self.assertLogs("agent_companion.speech", "DEBUG") as logs,
              patch("agent_companion.speech.voice.monotonic", new=lambda: now),
              patch("agent_companion.speech.voice_endpoint.monotonic", new=lambda: now)):
            voice = await self._channel(model, snapshots=snapshots)
            voice._previous_confirmed = "合成上下文"
            self._frames(voice, 3, hot=True)
            turn = voice._turns.popleft()
            now = 100.050
            worker = asyncio.create_task(voice._transcribe_stream(turn))
            await _until(lambda: callbacks)
            now = 100.352
            self._frames(voice, 11)  # 首次探测时，还没有转写。
            now = 100.402
            callbacks[0](TranscriptSnapshot("合成中间结果", 96))
            now = 100.416
            self._frames(voice, 2)
            now = 100.421
            await _until(lambda: model.calls)
            now = 100.509
            await self._ready(voice, model)
            now = 100.544
            self._frames(voice, 4)
            now = 100.593
            await asyncio.wait_for(worker, 1)

        messages = [r.getMessage() for r in logs.records]
        pause, = [m for m in messages if m.startswith("voice endpoint latency;")]
        self.assertIn(f"turn={turn.id} pause=1 reason=early fallback=-", pause)
        self.assertIn("speech_to_probe_ms=352 asr_wait_ms=50 probe_to_request_ms=64 budget_ms=300", pause)
        self.assertIn("queue_ms=5 model_ms=88 server_ms=- result_to_poll_ms=35 poll_to_end_ms=0 "
                      "speech_to_end_ms=544", pause)
        self.assertIn(f"voice turn latency; turn={turn.id} asr_start_ms=50 first_snapshot_ms=402 "
                      "speech_to_endpoint_ms=544 endpoint_to_transcript_ms=49 speech_to_transcript_ms=593", messages)
        self.assertNotIn("合成", "\n".join(messages))

    async def test_latency_distinguishes_cancelled_pause_from_next_pause_without_transcript(self):
        model = _Model()
        now = 100.0
        with (self.assertLogs("agent_companion.speech.voice_endpoint", "DEBUG") as logs,
              patch("agent_companion.speech.voice.monotonic", new=lambda: now),
              patch("agent_companion.speech.voice_endpoint.monotonic", new=lambda: now)):
            voice = await self._channel(model)
            self._frames(voice, 3, hot=True)
            turn = voice._stream_turn
            now = 100.352
            await self._request(voice, model)
            now = 100.416
            self._frames(voice, 1, hot=True)
            await _until(model.cancelled.is_set)
            now = 100.768
            self._frames(voice, 11)
            now = 101.440
            self._frames(voice, 21)

        first, second = [s for s in logs.output if "voice endpoint latency;" in s]
        self.assertIn(f"turn={turn.id} pause=1 reason=speech_resumed", first)
        self.assertIn("asr_wait_ms=0", first)
        self.assertIn("model_ms=64 server_ms=- result_to_poll_ms=-", first)
        self.assertIn(f"turn={turn.id} pause=2 reason=default fallback=no_fresh_transcript", second)
        self.assertIn("asr_wait_ms=672 probe_to_request_ms=-", second)
        self.assertIn("model_ms=-", second)
        self.assertIn("speech_to_end_ms=1024", second)
        self.assertEqual(len(model.calls), 1)

    async def test_early_requires_exact_pcm_coverage_including_preroll(self):
        for coverage, early in (("covered", True), (None, False), (96, False)):
            with self.subTest(coverage=coverage):
                model = _Model()
                voice = await self._channel(model)
                self._frames(voice, 2)  # 实际送流音频包含预卷，不能仅按说话帧数计算。
                self._frames(voice, 3, hot=True)
                turn = voice._stream_turn
                self.assertEqual(turn.recorded_bytes // 32, 160)
                await self._request(voice, model, end=coverage)
                self.assertEqual(model.calls[0]["state"]["previous_assistant"], "")
                await self._ready(voice, model)
                self.assertFalse(turn.ended.done())  # HTTP 任务不自行改变音频生命周期。
                self._frames(voice, 1)
                self.assertEqual(turn.ended.done(), early)
                if not early:
                    self._frames(voice, 20)
                self.assertIsNotNone(turn.endpoint_at)
                self.assertFalse(turn.aborted.done())

    async def test_ready_early_rechecks_bailian_final_timing_before_applying(self):
        cases = (
            ({}, 512, True),  # 没有提供时间不应清掉旧证据。
            ({"begin_time": 540, "end_time": 512}, None, False),
            ({"begin_time": 96, "end_time": 512, "words": [{"end_time": True}]}, None, False),
            ({"begin_time": 96, "end_time": 544, "words": [{"begin_time": 416, "end_time": 448}]}, 448, False),
        )
        for timing, expected_end, early in cases:
            with self.subTest(timing=timing):
                socket, model = _Socket(), _Model()
                asr = BailianASR(BailianConnection("test-only", "workspace"), timeout=1, max_audio_seconds=10)

                def final(timing):
                    socket.event("result-generated", {"output": {"sentence": {
                        "sentence_id": 1, "sentence_end": True, "text": "合成最终稿", **timing,
                    }}})

                async with _using_socket(socket):
                    voice = await self._channel(model, snapshots=asr.capabilities().streaming_snapshots)
                    self._frames(voice, 16, hot=True)  # 最新人声末点为 512ms。
                    turn = voice._stream_turn
                    self._frames(voice, 10)
                    request = asyncio.create_task(voice._recognize_stream(turn))
                    try:
                        await _until(lambda: sum(len(item) for item in socket.messages if isinstance(item, bytes))
                                     >= 544 * 32)
                        final({"begin_time": 96, "end_time": 512})
                        await _until(lambda: voice._endpoint._snapshot.end_ms == 512)
                        self._frames(voice, 1)
                        await _until(lambda: len(model.calls) == 1)
                        await self._ready(voice, model)
                        self.assertEqual(voice._endpoint._worker.result(), "early")

                        received = socket.received.qsize()
                        final(timing)
                        socket.sentence(0, "", heartbeat=True)  # 读到心跳时，前一条重复终稿已处理。
                        await _until(lambda: socket.received.qsize() >= received + 2)
                        self.assertEqual(voice._endpoint._snapshot.end_ms, expected_end)
                        self._frames(voice, 1)
                        self.assertEqual(turn.ended.done(), early)
                        if not early:
                            self._frames(voice, 20)
                        await asyncio.wait_for(socket.finish.wait(), 1)
                        socket.event("task-finished")
                        text, _ = await asyncio.wait_for(request, 1)
                        self.assertEqual(text, "合成最终稿")
                        self.assertEqual(len(model.calls), 1)
                    finally:
                        if not request.done():
                            voice.stop_io()
                            await asyncio.wait((request,), timeout=1)

    async def test_two_separate_pauses_get_one_second_each_without_resetting_clock(self):
        for evidence in ("begin", "end"):
            with self.subTest(evidence=evidence):
                model = _Model("continuing", 0.92)
                voice = await self._channel(model)
                self._frames(voice, 3, hot=True)
                turn = voice._stream_turn
                resume_at = None
                for index in (1, 2):
                    text = "合成第一段……" if index == 1 else "合成第一段、接着有第二段……"
                    begin = resume_at if index == 2 and evidence == "begin" else None
                    end = "covered" if index == 2 and evidence == "end" else None
                    await self._request(voice, model, end=end, begin=begin, text=text, count=index)
                    await self._ready(voice, model)
                    self._frames(voice, 51)  # 11 + 51 = 62 静默帧；未从回包重算。
                    self.assertEqual(voice._quiet_frames, 62)
                    self.assertEqual(voice._endpoint.limit, 63)
                    self.assertFalse(turn.ended.done())
                    if index == 1:
                        resume_at = turn.recorded_bytes // 32
                        self._frames(voice, 1, hot=True)
                        self.assertEqual(voice._endpoint.limit, 32)
                        self.assertEqual(voice._quiet_frames, 0)
                self._frames(voice, 1)
                self.assertIsNotNone(turn.endpoint_at)
                self.assertEqual(len(model.calls), 2)

    async def test_revision_cancels_inflight_or_applied_extension_and_does_not_retry(self):
        for applied in (False, True):
            with self.subTest(applied=applied):
                model = _Model("continuing", 0.99)
                voice = await self._channel(model)
                self._frames(voice, 3, hot=True)
                await self._request(voice, model)
                if applied:
                    await self._ready(voice, model)
                    self._frames(voice, 25)
                    self.assertEqual(voice._endpoint.limit, 63)
                turn = voice._stream_turn
                self._snapshot(voice, "合成改写", end=None)
                self._frames(voice, max(1, 32 - voice._quiet_frames))
                self.assertIsNotNone(turn.endpoint_at)
                if not applied:
                    await _until(model.cancelled.is_set)
                self.assertEqual(len(model.calls), 1)

    async def test_missing_or_old_snapshot_after_resume_does_not_reuse_previous_text(self):
        model = _Model("continuing")
        voice = await self._channel(model)
        self._frames(voice, 3, hot=True)
        self._frames(voice, 12)
        self.assertIsNone(voice._endpoint._worker)
        self._snapshot(voice, "第一段", end=96)
        self._frames(voice, 1)  # 越过触发点后有快照，仍可启动请求。
        await _until(lambda: len(model.calls) == 1)
        await self._ready(voice, model)
        self._frames(voice, 1)
        self._frames(voice, 1, hot=True)
        self._snapshot(voice, "第一段", end=None)  # 只有时间变化，不产生新转写版本。
        self._frames(voice, 11)
        self.assertIsNone(voice._endpoint._worker)
        self._snapshot(voice, "第一段。", end=None)  # 只改标点不算新的人声。
        self._frames(voice, 1)
        self.assertIsNone(voice._endpoint._worker)
        self._snapshot(voice, "第一段改写", end=96)  # 有明确证据只覆盖上一次人声。
        self._frames(voice, 20)
        self.assertIsNone(voice._stream_turn)
        self.assertEqual(len(model.calls), 1)

    async def test_late_previous_speech_does_not_consume_resumed_pause_opportunity(self):
        model = _Model("continuing")
        voice = await self._channel(model)
        self._frames(voice, 3, hot=True)  # 上一段人声到 96ms。
        self._frames(voice, 12)
        self._snapshot(voice, "合成第一段", end=96)
        self.assertEqual(voice._stream_turn.recorded_bytes // 32, 480)
        self._frames(voice, 1, hot=True)  # 本段人声为 [480, 512)ms。
        text = "合成第一段加上后续文字"
        self._frames(voice, 11)
        for end, begin in ((110, None), (None, None), (None, 110), (480, None), (None, 512)):
            with self.subTest(end=end, begin=begin):
                self._snapshot(voice, text, end=end, begin=begin)
                self._frames(voice, 1)
                self.assertIsNone(voice._endpoint._worker)
        # 文本不必再次改变；可信的本段起点补到之后，仍可首次判定。
        self._snapshot(voice, text, end=None, begin=480)
        self._frames(voice, 1)
        await _until(lambda: len(model.calls) == 1)
        await self._ready(voice, model)
        self._frames(voice, 1)
        self.assertEqual(voice._endpoint.limit, 63)

    async def test_resume_position_includes_speaker_gate_lead_in(self):
        model = _Model()
        voice = await self._channel(model)
        opening = ((True, _HOT),) * 3 + ((False, _QUIET),) * 12 + ((True, _HOT),)
        voice._begin_turn(OpeningAudio(opening, lead_in=_QUIET * 2))
        turn = voice._stream_turn
        self.assertEqual(turn.recorded_bytes // 32, 576)
        self._snapshot(voice, end=512)  # 加上门控预卷后，本段在 544ms 才开始。
        self._frames(voice, 11)
        self.assertIsNone(voice._endpoint._worker)
        self._snapshot(voice, end=576)
        self._frames(voice, 1)
        await _until(lambda: len(model.calls) == 1)
        await self._ready(voice, model)
        self._frames(voice, 1)
        self.assertTrue(turn.ended.done())
        self.assertFalse(turn.aborted.done())

    async def test_safe_fallback_for_low_probability_uncertain_failure_and_timeout(self):
        for choice, probability, failure, timeout in (
            ("done", 0.94, None, False), ("continuing", 0.89, None, False),
            ("uncertain", 0.99, None, False), ("done", 0.99, RuntimeError("synthetic detail"), False),
            ("done", 0.99, None, True), ("done", 0.99, asyncio.CancelledError(), False),
        ):
            with self.subTest(choice=choice, probability=probability, timeout=timeout, failure=type(failure)):
                model = _Model(choice, probability, failure=failure)
                voice = await self._channel(model)
                with self.assertLogs("agent_companion.speech.voice_endpoint", "DEBUG") as logs:
                    self._frames(voice, 3, hot=True)
                    await self._request(voice, model)
                    if timeout:
                        await _until(model.cancelled.is_set)
                    else:
                        await self._ready(voice, model)
                    self._frames(voice, 20)
                    self.assertIsNotNone(voice._stream_turn)
                    self._frames(voice, 1)
                self.assertIsNone(voice._stream_turn)
                self.assertNotIn("synthetic detail", "\n".join(logs.output))
                self.assertNotIn("合成话轮", "\n".join(logs.output))
                summary, = [s for s in logs.output if "voice endpoint latency;" in s]
                self.assertIn("reason=default", summary)
                self.assertRegex(summary, r"model_ms=\d+ ")
                self.assertRegex(summary, r"poll_to_end_ms=\d+ ")
                if timeout:
                    self.assertTrue(any("reason=timeout" in line for line in logs.output))
                    self.assertIn("fallback=timeout", summary)

    async def test_requires_whole_batch_no_backlog_and_default_wins_at_boundary(self):
        for race in ("speech", "gap", "backlog", "deadline", "cap"):
            with self.subTest(race=race):
                model = _Model("continuing" if race == "deadline" else "done")
                voice = await self._channel(model, maximum=0.48 if race == "cap" else 120)
                self._frames(voice, 3, hot=True)
                turn = voice._stream_turn
                await self._request(voice, model)
                if race == "deadline":
                    self._frames(voice, 20)
                await self._ready(voice, model)
                if race in ("speech", "gap", "backlog"):
                    self._queue(voice, 8 if race == "backlog" else 1)
                    self._queue(voice, 1, hot=True, gap=race == "gap")
                    self._batch(voice)
                    self.assertIsNone(turn.endpoint_at)
                    self.assertEqual(turn.aborted.done(), race == "gap")
                    if race == "backlog":
                        self._batch(voice)
                        self.assertIsNone(turn.endpoint_at)
                elif race == "cap":
                    self._frames(voice, 1)
                    self.assertTrue(voice._ignoring_tail)
                    self.assertFalse(turn.ended.done())
                    self._frames(voice, 20)
                    self.assertIsNotNone(turn.endpoint_at)
                else:
                    self._frames(voice, 1)
                    self.assertIsNotNone(turn.endpoint_at)
                self.assertEqual(voice._endpoint.limit, 32)

    async def test_extension_rechecks_default_deadline_when_committing_on_frame_31(self):
        model = _Model("continuing")
        voice = await self._channel(model)
        self._frames(voice, 3, hot=True)
        turn = voice._stream_turn
        await self._request(voice, model)
        self._frames(voice, 19)
        await self._ready(voice, model)
        self.assertEqual(voice._quiet_frames, 30)
        self.assertEqual(voice._endpoint._worker.result(), "extend")

        cutoff = monotonic() + 1
        with (patch.object(voice._endpoint, "default_cutoff", return_value=cutoff),
              patch("agent_companion.speech.voice_endpoint.monotonic", side_effect=(cutoff - 0.001, cutoff))):
            self._frames(voice, 1)
        self.assertEqual(voice._quiet_frames, 31)
        self.assertEqual(voice._endpoint.limit, 32)
        self.assertFalse(turn.ended.done())
        self._frames(voice, 1)
        self.assertTrue(turn.ended.done())

    async def test_endpoint_commit_orders_new_speech_and_gaps(self):
        for before in (True, False):
            for gap in (False, True):
                with self.subTest(before=before, gap=gap):
                    model = _Model()
                    voice = await self._channel(model)
                    self._frames(voice, 3, hot=True)
                    turn = voice._stream_turn
                    await self._request(voice, model)
                    await self._ready(voice, model)
                    commit = voice._capture.try_commit_endpoint

                    def race(sequence, live, *, cutoff):
                        if before:
                            self._queue(voice, 1, hot=True, gap=gap)
                        result = commit(sequence, live, cutoff=cutoff)
                        self.assertEqual(result, not before)
                        if not before:
                            self.assertIsNotNone(live.endpoint_at)
                            self.assertFalse(live.ended.done())  # 已封录，尚未通知 EOF。
                            self.assertFalse(live.offer(_HOT))
                            self._queue(voice, 1, hot=True, gap=gap)
                        return result

                    with patch.object(voice._capture, "try_commit_endpoint", side_effect=race):
                        self._frames(voice, 1)
                    self.assertEqual(turn.ended.done(), not before)
                    self.assertEqual(turn.endpoint_at is not None, not before)
                    self._batch(voice)
                    if before:
                        self.assertEqual(turn.aborted.done(), gap)
                        self.assertIsNone(turn.endpoint_at)
                        if not gap:
                            self.assertIs(voice._stream_turn, turn)
                            self.assertEqual(voice._quiet_frames, 0)
                    else:
                        self.assertFalse(turn.aborted.done())
                        if gap:
                            self._frames(voice, voice._end_frames)
                        self._frames(voice, 3 if gap else 2, hot=True)
                        self.assertIsNotNone(voice._stream_turn)
                        self.assertIsNot(voice._stream_turn, turn)
                        self.assertEqual(voice._stream_turn.recorded_bytes, (3 + int(gap)) * len(_HOT))

    async def test_endpoint_commit_rechecks_unlocked_producer_sequence_and_deadline(self):
        for event in ("frame", "overflow", "deadline"):
            with self.subTest(event=event):
                model = _Model()
                voice = await self._channel(model)
                self._frames(voice, 3, hot=True)
                turn = voice._stream_turn
                await self._request(voice, model)
                await self._ready(voice, model)
                commit = voice._capture.try_commit_endpoint

                def race(sequence, live, *, cutoff):
                    injected = False

                    def clock():
                        nonlocal injected
                        if not injected:
                            injected = True
                            self.assertTrue(voice._capture._lock.locked())
                            if event != "deadline":
                                self._queue(voice, 1, hot=True, gap=event == "overflow")
                            return monotonic()
                        return cutoff if event == "deadline" else monotonic()

                    with patch("agent_companion.speech.voice.monotonic", side_effect=clock):
                        return commit(sequence, live, cutoff=cutoff)

                with patch.object(voice._capture, "try_commit_endpoint", side_effect=race):
                    self._frames(voice, 1)
                self.assertIsNone(turn.endpoint_at)
                self.assertFalse(turn.ended.done())
                self.assertEqual(voice._capture.loss_totals()[2], int(event != "deadline"))

    async def test_cancelled_request_cannot_affect_subsequent_turn_even_if_it_returns(self):
        model = _Model(late=True)
        voice = await self._channel(model)
        self._frames(voice, 3, hot=True)
        await self._request(voice, model)
        old = voice._stream_turn
        self._frames(voice, 1, gap=True)
        await _until(model.cancelled.is_set)
        self.assertTrue(old.aborted.done())
        self._frames(voice, 32)
        self._frames(voice, 3, hot=True)
        turn = voice._stream_turn
        self.assertIsNot(turn, old)
        self._frames(voice, 11)
        model.release.set()
        await _until(lambda: voice._endpoint._worker is None)
        self._frames(voice, 1)
        self.assertFalse(turn.ended.done())
        self.assertEqual(len(model.calls), 1)

    async def test_asr_failure_invalidates_ready_guess_and_ignores_late_snapshot(self):
        fail = asyncio.Event()
        callbacks = []

        async def snapshots(frames, emit, _):
            await anext(frames)
            emit(TranscriptSnapshot("合成话轮", 96))
            callbacks.append(emit)
            await fail.wait()
            raise AsrError("synthetic_failure")

        model = _Model()
        voice = await self._channel(model, snapshots=snapshots)
        self._frames(voice, 3, hot=True)
        turn = voice._stream_turn
        task = asyncio.create_task(voice._recognize_stream(turn))
        await _until(lambda: callbacks)
        self._frames(voice, 11)
        await self._ready(voice, model)
        fail.set()
        with self.assertRaises(AsrError):
            await task
        callbacks[0](TranscriptSnapshot("合成迟到快照", 96))
        self._frames(voice, 1)
        self.assertFalse(turn.ended.done())
        self.assertEqual(len(model.calls), 1)
