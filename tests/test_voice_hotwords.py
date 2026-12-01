import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent_companion.protocol import DeliveryStatus, Receipt
from agent_companion.speech.asr import StreamingASR
from agent_companion.speech.hotwords import HotwordSnapshot
from agent_companion.speech.voice import VoiceChannel
from test_voice import _ASR, _Device, _SETTINGS, _TTS, _Vad, _reply


_SELECT = "agent_companion.speech.voice_hotwords.select_hotwords"
_EXECUTOR = "agent_companion.speech.voice_hotwords.ThreadPoolExecutor"
_TEXT = "示" * 21


class VoiceHotwordsTest(unittest.IsolatedAsyncioTestCase):
    def _voice(self, *, hotwords_enabled=False):
        voice = VoiceChannel(_ASR(), _TTS(), _Vad(), _SETTINGS, asr_timeout=1, max_audio_seconds=30,
                             streaming=Mock(spec=StreamingASR),
                             streaming_hotwords=AsyncMock() if hotwords_enabled else None)
        self.addCleanup(voice.stop_io)
        return voice

    async def _deliver(self, voice, confirmed, status=DeliveryStatus.FULL):
        # 生成流不必成功或结束；热词只看播放层的确认回执，不能从流中取正文。
        reply = _reply("probe", "未确认正文" * 6, close=False)
        receipt = Receipt(reply.info.reply_id, status, confirmed)
        with patch.object(voice._output, "deliver", return_value=receipt) as play:
            self.assertIs(await voice.deliver(reply), receipt)
            play.assert_awaited_once_with(reply)

    async def _wait_refresh(self, refresh):
        done, _ = await asyncio.wait((refresh,), timeout=2)
        self.assertIn(refresh, done)

    async def test_default_is_disabled(self):
        voice = self._voice()
        with patch(_SELECT) as select:
            await self._deliver(voice, _TEXT)
            self.assertIsNone(voice._hotwords)
            self.assertIsNone(voice.hotword_snapshot)
            select.assert_not_called()

    async def test_only_full_receipts_above_twenty_non_whitespace_characters_enter_window(self):
        voice = self._voice(hotwords_enabled=True)
        twenty = "　 甲\n" * 20
        twenty_one = twenty + "\t乙　"
        snapshot = HotwordSnapshot(chinese=("示例",))
        with patch(_SELECT, return_value=snapshot) as select:
            for status in DeliveryStatus:
                if status != DeliveryStatus.FULL:
                    await self._deliver(voice, twenty_one, status)
            for confirmed in ("", twenty):
                await self._deliver(voice, confirmed)
            self.assertIsNone(voice._hotwords._refresh)
            await self._deliver(voice, twenty_one)
            await self._wait_refresh(voice._hotwords._refresh)
            select.assert_called_once_with((twenty_one,))
            self.assertIs(voice.hotword_snapshot, snapshot)

    async def test_slow_refresh_keeps_old_snapshot_and_coalesces_to_latest_twenty_replies(self):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))  # VAD 使用默认池。
        voice = self._voice(hotwords_enabled=True)
        entered, release = asyncio.Event(), Event()
        first, blocked = _TEXT + "0", _TEXT + "1"
        more = [_TEXT + str(i) for i in range(2, 21)]
        old, intermediate, newest = (HotwordSnapshot(english=(term,)) for term in ("first", "slow", "latest"))

        def select(replies):
            if replies[-1] == first:
                return old
            if replies[-1] == blocked:
                loop.call_soon_threadsafe(entered.set)
                release.wait(5)
                return intermediate
            return newest

        try:
            with patch(_SELECT, side_effect=select) as choose:
                await self._deliver(voice, first)
                await self._wait_refresh(voice._hotwords._refresh)
                self.assertIs(voice.hotword_snapshot, old)
                await self._deliver(voice, blocked)
                busy = voice._hotwords._refresh
                await asyncio.wait_for(entered.wait(), 2)
                for reply in more:
                    await self._deliver(voice, reply)
                self.assertIs(voice._hotwords._refresh, busy)
                self.assertIs(voice.hotword_snapshot, old)
                self.assertFalse(busy.done())
                self.assertEqual(choose.call_count, 2)
                await asyncio.wait_for(asyncio.to_thread(lambda: None), 2)
                release.set()
                await self._wait_refresh(busy)
                # 后续计算很快，也可能已在本次唤醒前完成。
                latest = voice._hotwords._refresh
                if latest is not None:
                    await self._wait_refresh(latest)
                self.assertIs(voice.hotword_snapshot, newest)
                self.assertEqual([call.args[0] for call in choose.call_args_list],
                                 [(first,), (first, blocked), (blocked, *more)])
        finally:
            release.set()

    async def test_disconnect_does_not_wait_or_share_state_with_another_call(self):
        loop = asyncio.get_running_loop()
        entered, finished = asyncio.Event(), asyncio.Event()
        release = Event()
        first, second = self._voice(hotwords_enabled=True), self._voice(hotwords_enabled=True)
        blocked = _TEXT + "甲"
        other = _TEXT + "乙"
        first_snapshot = HotwordSnapshot(chinese=("甲",))
        second_snapshot = HotwordSnapshot(chinese=("乙",))

        def select(replies):
            if replies[-1] == blocked:
                loop.call_soon_threadsafe(entered.set)
                release.wait(5)
                loop.call_soon_threadsafe(finished.set)
                return first_snapshot
            return second_snapshot

        try:
            with patch(_SELECT, side_effect=select) as choose:
                async with second.connected(_Device(), lambda *_: None, capture_enabled=False):
                    async with first.connected(_Device(), lambda *_: None, capture_enabled=False):
                        await self._deliver(first, blocked)
                        state = first._hotwords
                        refresh = state._refresh
                        await asyncio.wait_for(entered.wait(), 2)
                        self.assertIsNone(first.hotword_snapshot)
                        await self._deliver(first, _TEXT + "丙")  # 关机时放弃合并等待的回复。
                        await self._deliver(second, other)
                        await self._wait_refresh(second._hotwords._refresh)
                        self.assertIs(second.hotword_snapshot, second_snapshot)
                    self.assertFalse(finished.is_set())
                    self.assertTrue(refresh.cancelled())
                    self.assertFalse(state._replies)
                    release.set()
                    await asyncio.wait_for(finished.wait(), 2)
                    self.assertIsNone(state.snapshot)
                    self.assertIsNone(first.hotword_snapshot)
                    self.assertIs(second.hotword_snapshot, second_snapshot)
                self.assertIsNone(second.hotword_snapshot)
                self.assertEqual([call.args[0] for call in choose.call_args_list], [(blocked,), (other,)])
        finally:
            release.set()

    async def test_receipt_returning_after_stop_does_not_submit_a_refresh(self):
        voice = self._voice(hotwords_enabled=True)
        entered, release = asyncio.Event(), asyncio.Event()
        receipt = Receipt("late", DeliveryStatus.FULL, _TEXT)

        async def play(_reply):
            entered.set()
            await release.wait()
            return receipt

        with patch.object(voice._output, "deliver", side_effect=play), patch(_SELECT) as select:
            delivery = asyncio.create_task(voice.deliver(_reply("late", _TEXT)))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                voice.stop_io()
            finally:
                release.set()
                self.assertIs(await asyncio.wait_for(delivery, 2), receipt)
            self.assertIsNone(voice.hotword_snapshot)
            select.assert_not_called()

    async def test_unavailable_result_and_refresh_errors_clear_previous_snapshot(self):
        voice = self._voice(hotwords_enabled=True)
        snapshot = HotwordSnapshot(chinese=("示例",))
        state = voice._hotwords
        with self.assertNoLogs("agent_companion.speech.voice_hotwords", level="DEBUG"):
            with patch(_SELECT, side_effect=(snapshot, None, snapshot, RuntimeError("synthetic"), snapshot)):
                for expected in (snapshot, None, snapshot, None, snapshot):
                    await self._deliver(voice, _TEXT)
                    await self._wait_refresh(state._refresh)
                    self.assertIs(voice.hotword_snapshot, expected)

    async def test_thread_start_failure_discards_real_queued_work_and_disables_call(self):
        executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown, wait=False, cancel_futures=True)
        queued_at_start = []

        def fail_start():
            queued_at_start.append(executor._work_queue.qsize())
            raise RuntimeError("synthetic thread start failure")

        with patch(_EXECUTOR, return_value=executor) as create, patch(_SELECT) as select:
            voice = self._voice(hotwords_enabled=True)
            state = voice._hotwords
            with patch.object(Thread, "start", side_effect=fail_start):
                await self._deliver(voice, _TEXT)
            self.assertEqual(queued_at_start, [1])  # 实际 submit 已在启动线程前入队。
            # 没有工作线程运行，队列至多只剩 shutdown 的结束标记。
            while not executor._work_queue.empty():
                self.assertIsNone(executor._work_queue.get_nowait())
            for _ in range(3):
                await self._deliver(voice, _TEXT)
            create.assert_called_once()
            select.assert_not_called()
            self.assertIsNone(voice.hotword_snapshot)
            self.assertIsNone(state._refresh)
            self.assertFalse(state._replies)

    async def test_executor_creation_failure_does_not_retry_in_same_call(self):
        with patch(_EXECUTOR, side_effect=RuntimeError("synthetic")) as create:
            voice = self._voice(hotwords_enabled=True)
            for _ in range(2):
                await self._deliver(voice, _TEXT)
            create.assert_called_once()
            self.assertIsNone(voice.hotword_snapshot)
            self.assertFalse(voice._hotwords._replies)

    async def test_resubmission_failure_from_publish_clears_snapshot(self):
        voice = self._voice(hotwords_enabled=True)
        state = voice._hotwords
        snapshot = HotwordSnapshot(chinese=("示例",))
        with patch(_SELECT, return_value=snapshot):
            await self._deliver(voice, _TEXT)
            refresh = state._refresh
            await self._deliver(voice, _TEXT + "乙")
            with patch.object(state._executor, "submit", side_effect=RuntimeError("synthetic")) as submit:
                await self._wait_refresh(refresh)
                submit.assert_called_once()
            self.assertIs(refresh.result(), snapshot)
            self.assertIsNone(voice.hotword_snapshot)
            self.assertIsNone(state._refresh)
            self.assertFalse(state._replies)
