"""设备无关的实时语音通道：本地打断、话轮转写与语音投递。"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import io
import logging
from threading import Lock
from time import monotonic
import wave

from ..config import VoiceSettings, require_asr_audio_seconds
from ..models.decision import DecisionModel
from ..protocol import DeliveryStatus, Receipt, ReplyStream
from .asr import (MAX_AUDIO_BYTES, AsrError, AudioFile, FileASR, StreamingASR, StreamingHotwordASR,
                  StreamingSnapshotASR, TranscriptSnapshot)
from .audio import AudioDevice, AudioFormat
from .hotwords import HotwordSnapshot
from .playback import VoiceOutput
from .speaker import CallSpeaker, EnrollmentTurn, OpeningAudio, OpeningGate
from .tts import StreamingTTS
from .vad import INPUT_BYTES, INPUT_RATE, SAMPLE_BYTES, VoiceDetector, VoiceSetupError, silence_frames
from .voice_endpoint import VoiceEndpoint, elapsed_ms
from .voice_hotwords import CallHotwords
from .voice_segments import SegmentJob, SegmentedTurn
from .voice_stream import StreamingTurn

_LOG = logging.getLogger(__name__)
_WAV_HEADER_BYTES = 44  # wave 为本通道的单声道 16-bit PCM 写出的固定头长
_MAX_INPUT_FRAMES = 32  # 约 1 秒设备缓冲，溢出时丢弃不完整话轮
_MAX_ASR_TURNS = 2  # 含在途请求；不无限累积录音
_VAD_BATCH = 8
_DEVICE_CHECK_SECONDS = 1
_MIN_SEGMENT_BYTES = 10 * INPUT_RATE * SAMPLE_BYTES
_CAPTURE_STALL_SECONDS = 2.0  # 接通后首帧也用此宽限，远大于 32 ms 的正常采集周期。

# 状态为 None 表示只交付一条转写，不结束仍在进行的其他话轮。
# 仅确定为空且真正打断过播报的当前话轮，以 ("", False) 请求唤醒。
VoiceInput = Callable[[str | None, bool | None], None]


@dataclass(slots=True)
class _AsrRequest:
    task: asyncio.Task[str] = field(init=False)
    owner: object | None = None  # 只持有身份标记，不持有话轮或其 PCM。
    early: bool = False
    timed_out: bool = False
    waiting_for_retry_cleanup: bool = False
    finished_at: float | None = None


class _CaptureQueue:
    def __init__(self) -> None:
        self._lock = Lock()
        self._frames: deque[tuple[int, bytes]] = deque(maxlen=_MAX_INPUT_FRAMES)
        self._sequence = 0
        # 设备回调只累加计数，不在实时线程写日志。
        self._driver_overflows = 0
        self._queue_overwrites = 0
        self._lock_misses = 0
        self._invalid_frames = 0
        self._last_sample_at: float | None = None  # 和帧序一样，只由设备输入线程写入。
        self._enabled_at: float | None = None  # 由事件循环启用或封闸，每个队列仅用于一通。
        self._closed = False

    def enable(self) -> None:
        with self._lock:
            if not self._closed and self._enabled_at is None:
                self._enabled_at = monotonic()

    def _deadline(self, enabled_at: float) -> float:
        last = self._last_sample_at
        return (enabled_at if last is None else last) + _CAPTURE_STALL_SECONDS

    def stall_remaining(self) -> float | None:
        enabled_at = self._enabled_at
        if enabled_at is None:
            return None
        now = monotonic()
        return self._deadline(enabled_at) - now

    def push(self, pcm: memoryview, overflow: bool = False) -> None:
        enabled_at = self._enabled_at
        if enabled_at is None:
            return  # 接通前不计入帧序，第一帧不能被当作采集缺口。
        self._sequence += 2 if overflow else 1
        if overflow:
            self._driver_overflows += 1
        if pcm.nbytes != INPUT_BYTES:
            self._invalid_frames += 1
            return
        now = monotonic()
        if now >= self._deadline(enabled_at):
            return  # 迟到帧不能在监测任务醒来前重置已过的截止。
        if not overflow:
            # 原始数据仍在到达；处理侧覆盖旧帧或抢锁丢帧是采集缺口，不是采集停滞。
            self._last_sample_at = now
        if not self._lock.acquire(blocking=False):
            self._lock_misses += 1
            return
        try:
            if self._enabled_at is not None:
                if len(self._frames) == self._frames.maxlen:
                    self._queue_overwrites += 1
                self._frames.append((self._sequence, bytes(pcm)))
        finally:
            self._lock.release()

    def loss_totals(self) -> tuple[int, int, int, int]:
        # 只供诊断：读取本通累计值，不加锁，也不尝试归因到某一个缺口。
        return self._driver_overflows, self._queue_overwrites, self._lock_misses, self._invalid_frames

    def drain(self) -> list[tuple[int, bytes]]:
        with self._lock:
            return [self._frames.popleft() for _ in range(min(_VAD_BATCH, len(self._frames)))]

    def caught_up_at(self, sequence: int) -> float | None:
        with self._lock:
            # 连回调未能入队的帧也要算在内，不能只检查队列是否为空。
            sampled_at = self._last_sample_at
            return sampled_at if not self._frames and self._sequence == sequence else None

    def try_commit_endpoint(self, sequence: int, turn: StreamingTurn, *, cutoff: float) -> bool:
        with self._lock:
            if self._enabled_at is None or self._frames or self._sequence != sequence:
                return False
            # 先立起录音边界，等最后一次读帧序才提交。回调在锁外递增帧序，
            # 即使抢锁失败，也会让提交前到达的帧撤销这个尚未发布的边界。
            # 提交后的帧归下一轮；端点只由本事件循环访问，EOF 通知留在锁外。
            turn.endpoint_at = monotonic()
            if self._sequence == sequence and monotonic() < cutoff:
                return True
            turn.endpoint_at = None
            return False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._enabled_at = None
            self._frames.clear()


def _wav(pcm: bytes) -> AudioFile:
    file = io.BytesIO()
    with wave.open(file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_BYTES)
        wav.setframerate(INPUT_RATE)
        wav.writeframes(pcm)
    return AudioFile(file.getvalue())


class VoiceChannel:
    """只对当前语音生命周期投递；不因为打断取消主 Runtime。"""

    def __init__(self, asr: FileASR, tts: StreamingTTS, vad: VoiceDetector, settings: VoiceSettings, *,
                 asr_timeout: float, max_audio_seconds: float, streaming: StreamingASR | None = None,
                 streaming_hotwords: StreamingHotwordASR | None = None,
                 streaming_snapshots: StreamingSnapshotASR | None = None,
                 decision: DecisionModel | None = None) -> None:
        if decision is not None and (streaming is None or streaming_snapshots is None):
            raise VoiceSetupError("decision_model_requires_streaming_asr_snapshots")
        require_asr_audio_seconds(max_audio_seconds)
        file_samples = (MAX_AUDIO_BYTES - _WAV_HEADER_BYTES) // SAMPLE_BYTES
        if max_audio_seconds >= file_samples / INPUT_RATE:
            max_samples = file_samples
        else:
            # 用与 WAV 校验相同的时长比较，找到不超过上限的最大整样本数。
            max_samples = round(max_audio_seconds * INPUT_RATE)
            if max_samples / INPUT_RATE > max_audio_seconds:
                max_samples -= 1
        if max_samples < 1:
            raise VoiceSetupError("voice_asr_max_audio_seconds_below_one_sample")
        self._max_recording_bytes = max_samples * SAMPLE_BYTES
        self._asr, self._streaming, self._vad = asr, streaming, vad
        self._settings = settings
        self._asr_timeout = asr_timeout
        self._output = VoiceOutput(tts, settings)
        self._streaming_hotwords = streaming_hotwords if streaming is not None else None
        self._hotwords = CallHotwords() if self._streaming_hotwords is not None else None
        self._capture = _CaptureQueue()
        # 事件循环内的 FIFO，可摘除未被 worker 取得的流式话轮。
        self._turns: deque[bytes | SegmentJob | StreamingTurn] = deque()
        self._turns_ready = asyncio.Event()
        self._pending = 0
        self._asr_request: _AsrRequest | None = None
        self._asr_worker: asyncio.Task[None] | None = None
        self._on_input: VoiceInput | None = None
        self._speaking = False
        self._ignoring_tail = False
        self._tail_recording: bytes | None = None
        self._tail_text: str | None = None
        self._interrupted_turn: bytearray | bytes | SegmentedTurn | StreamingTurn | None = None
        self._obsolete_until = -float("inf")
        self._record: bytearray | None = None
        self._segment_turn: SegmentedTurn | None = None
        self._stream_turn: StreamingTurn | None = None
        self._stream_in_flight: StreamingTurn | None = None
        self._hot_frames = self._quiet_frames = 0
        self._discard_gap = False
        self._speaker: CallSpeaker | None = None
        self._opening_gate: OpeningGate | None = None
        self._enrollment: EnrollmentTurn | None = None
        self._preroll: deque[bytes] = deque(maxlen=settings.speech_frames + 3)
        self._speaker_match_frames = silence_frames(settings.speaker_match_min_speech_seconds, strict=True)
        pause = settings.segment_pause_seconds
        self._end_frames = silence_frames(settings.silence_seconds, strict=pause is not None)
        self._streaming_snapshots = streaming_snapshots if decision is not None else None
        self._endpoint = (VoiceEndpoint(decision, default_frames=self._end_frames,
                                       silence_seconds=settings.silence_seconds) if decision is not None else None)
        self._previous_confirmed = ""
        self._segment_frames = (silence_frames(pause, strict=True)
                                if pause is not None and streaming is None else None)
        self._last_sequence = 0
        self._opened = self._closed = False
        self._failed = self._io_stopped = False

    async def deliver(self, reply: ReplyStream) -> Receipt:
        reply.select_voice_delivery()
        if self._io_stopped:
            reply.abandon()
            return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)
        if self._failed:
            reply.abandon()
            return Receipt(reply.info.reply_id, DeliveryStatus.FAILED)
        if self._input_active or reply.info.started_at <= self._obsolete_until:
            reply.abandon()
            return Receipt(reply.info.reply_id, DeliveryStatus.ZERO)
        receipt = await self._output.deliver(reply)
        if self._endpoint is not None and not self._io_stopped and not self._failed and receipt.confirmed:
            self._previous_confirmed = receipt.confirmed
        if self._hotwords is not None:
            self._hotwords.accept(receipt)
        return receipt

    @property
    def hotword_snapshot(self) -> HotwordSnapshot | None:
        """立即读取最近一次完成的结果，不等待后台刷新。"""
        return None if self._hotwords is None else self._hotwords.snapshot

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def can_wake(self) -> bool:
        return not (self._failed or self._io_stopped or self._input_active)

    @property
    def _asr_task(self) -> asyncio.Task[str] | None:
        request = self._asr_request
        return request.task if request is not None else None

    @property
    def _input_active(self) -> bool:
        return self._speaking or self._ignoring_tail or self._pending > 0

    def bind_speaker(self, speaker: CallSpeaker) -> None:
        """由已确认的飞书来电路由在打开收音前绑定，非飞书语音不使用。"""
        if self._speaker is not None or self._io_stopped:
            raise RuntimeError("speaker binding is not available")
        self._speaker = speaker

    def enable_capture(self) -> None:
        self._capture.enable()

    def stop_io(self) -> None:
        """同步关闭输入和清除待播；设备和网络请求由 connected 收尾。"""
        self._io_stopped = True
        self._previous_confirmed = ""
        self._close_hotwords()
        self._close_speaker()
        self._capture.close()
        self._speaking = self._ignoring_tail = False
        self._tail_recording = None
        self._interrupted_turn = None
        self._tail_text = None  # 尚未结束的话轮没有交接；挂断只放行已入调度器的内容。
        self._record = None
        self._segment_turn = None
        self._preroll.clear()
        self._output.interrupt()
        self._stop_transcription(reason="io_stopped")

    def _close_hotwords(self) -> None:
        hotwords, self._hotwords = self._hotwords, None
        if hotwords is not None:
            hotwords.close()

    def _close_speaker(self) -> None:
        if self._speaker is not None:
            self._speaker.close()
            self._speaker = None
        self._opening_gate = None
        self._discard_enrollment("call_ended")

    def _discard_enrollment(self, reason: str) -> None:
        turn, self._enrollment = self._enrollment, None
        if turn is not None:
            turn.discard(reason=reason)

    def _finish_enrollment(self) -> None:
        turn, self._enrollment = self._enrollment, None
        if turn is not None:
            turn.finish()

    def _collect_speaker_frame(self, hot: bool, pcm: bytes) -> None:
        turn = self._enrollment
        if turn is None or self._speaker is None:
            return
        if not self._speaker.valid(turn.revision):
            self._discard_enrollment("invalidated")
        elif hot:
            turn.append(pcm)

    def _begin_turn(self, opening: OpeningAudio | None = None) -> None:
        if self._io_stopped:
            return
        self._speaking = True
        self._quiet_frames = 0
        self._obsolete_until = asyncio.get_running_loop().time()
        if self._streaming is None and self._segment_frames is None:
            _LOG.debug("voice turn started")
        self._interrupted_turn = None  # 新话轮作废先前尚未结算的唤醒资格。
        interrupted = self._output.interrupt()
        if self._on_input is not None:
            self._on_input(None, True)
        if self._io_stopped:  # 开口事件本身可能同步发现通话已经解绑。
            return
        if not self._discard_gap:
            lead_in = b""
            if opening is not None and opening.lead_in:
                # 有限容量优先留给原本已缓存的音频；只补紧邻命中窗口的整帧。
                room = self._max_recording_bytes // INPUT_BYTES - len(opening.frames)
                if room > 0:
                    lead_in = opening.lead_in[-room * INPUT_BYTES:]
            if opening is None and self._speaker is not None:
                self._enrollment = self._speaker.enrollment()
                if self._enrollment is not None:
                    for pcm in tuple(self._preroll)[-self._hot_frames:]:
                        self._enrollment.append(pcm)
            if self._streaming is not None:
                if self._pending < _MAX_ASR_TURNS:
                    turn = self._stream_turn = StreamingTurn(monotonic())
                    if self._endpoint is not None:
                        self._endpoint.begin(turn.id)
                    self._enqueue_turn(turn)
                else:
                    _LOG.warning("voice turn dropped (asr backlog)")
            elif self._segment_frames is None:
                self._record = bytearray()
            else:
                self._segment_turn = SegmentedTurn(lead_in=lead_in, recorded_bytes=len(lead_in))
            if interrupted:
                # 整轮文件路径此时的 bytearray 尚为空，不按真假值选择。
                self._interrupted_turn = (self._record if self._record is not None else
                                          self._stream_turn or self._segment_turn)
            if opening is None:
                preroll = b"".join(self._preroll)
                speech_bytes = self._hot_frames * INPUT_BYTES
                # 上限太短时先放入已确认的人声，不让开口前的静默占满。
                first_speech = len(preroll) - speech_bytes
                lead_in = min(first_speech, max(0, self._max_recording_bytes - speech_bytes))
                self._record_audio(preroll[first_speech - lead_in:], hot=True)
            else:
                if lead_in and self._segment_turn is None:
                    self._record_audio(lead_in, hot=False)
                buffered = opening.frames
                heard_voice = False
                for hot, pcm in buffered:
                    heard_voice |= hot
                    if heard_voice:
                        self._process(False, hot, pcm)
                    elif self._max_recording_bytes >= (len(buffered) + 1) * INPUT_BYTES:
                        self._record_audio(pcm, hot=False)
        self._preroll.clear()

    def _record_audio(self, pcm: bytes, *, hot: bool, resumed: bool = False) -> None:
        if self._streaming is not None:
            live = self._stream_turn
            if live is not None and not live.aborted.done():
                remaining = self._max_recording_bytes - live.recorded_bytes
                if not live.offer(pcm[:remaining]):
                    _LOG.warning("voice turn dropped (streaming ASR buffer full); turn=%s", live.id)
                    self._abort_stream_turn(reason="asr_backlog")
                elif live.recorded_bytes == self._max_recording_bytes:
                    self._finish_turn(ignore_tail=True)
                elif hot and self._endpoint is not None:
                    self._endpoint.speech(live.recorded_bytes,
                                          resume_at=live.recorded_bytes - len(pcm) if resumed else None)
            return
        turn = self._segment_turn
        if turn is not None:
            if turn.record(pcm, hot=hot, limit=self._max_recording_bytes):
                self._finish_turn(ignore_tail=True)
            return
        if self._record is None:
            return
        remaining = self._max_recording_bytes - len(self._record)
        self._record.extend(pcm[:remaining])
        if len(self._record) == self._max_recording_bytes:
            self._finish_turn(ignore_tail=True)

    def _enqueue_turn(self, turn: bytes | SegmentJob | StreamingTurn) -> None:
        assert self._pending < _MAX_ASR_TURNS
        self._pending += 1
        self._turns.append(turn)
        self._turns_ready.set()

    def _queue_segment(self, turn: SegmentedTurn, *, early_bytes: int = 0) -> None:
        turn.queued = True
        self._enqueue_turn(SegmentJob(turn, early_bytes))

    def _offer_segment(self) -> None:
        turn = self._segment_turn
        if (turn is None or not turn.needs_transcription or self._pending
                or (self._asr_task is not None and not self._asr_task.done())):
            return  # 提交是可选的；忙时保留录音，不能占用另一轮的最终提交位置。
        if turn.retry or len(turn.pcm) >= _MIN_SEGMENT_BYTES:
            self._queue_segment(turn, early_bytes=len(turn.pcm))

    def _abort_stream_turn(self, *, reason: str = "capture_gap") -> None:
        if self._endpoint is not None:
            self._endpoint.reset(reason)
        live, self._stream_turn = self._stream_turn, None
        if live is not None:
            self._turn_result(live, None)
            live.abort()
            if live in self._turns:
                # worker 取得话轮后只由其 finally 释放；旧请求清理由 _asr_request 跟踪。
                self._turns.remove(live)
                self._pending -= 1

    def _close_stream_turn(self) -> None:
        live, self._stream_turn = self._stream_turn, None
        if live is not None and not live.aborted.done():
            endpoint = live.endpoint_at if live.endpoint_at is not None else monotonic()
            live.finish(endpoint)
            _LOG.debug("voice turn endpoint detected; turn=%s at_mono_ms=%.0f", live.id, endpoint * 1000)
        self._report_input()

    def _close_segment_turn(self) -> None:
        turn, self._segment_turn = self._segment_turn, None
        if turn is not None:
            turn.closed = True
            turn.endpoint_at = monotonic()
            _LOG.debug("voice turn endpoint detected; turn=%s at_mono_ms=%.0f",
                       turn.asr_owner, turn.endpoint_at * 1000)
            # 在途前段与本轮尾段共享同一任务名额；由该任务决定后续需要提交的 PCM。
            if not turn.queued and (turn.needs_transcription or turn.parts):
                request = self._asr_request
                # 只有 worker 正在为异轮的补交额外等待时才不入队；刚取消的普通请求可能很快退出。
                if (turn.needs_transcription and request is not None and request.owner is not turn.asr_owner
                        and request.waiting_for_retry_cleanup and not request.task.done()):
                    _LOG.warning("voice segment transcription skipped (ASR busy); phase=final turn=%s",
                                 turn.asr_owner)
                elif self._pending < _MAX_ASR_TURNS:
                    self._queue_segment(turn)
                else:
                    _LOG.warning("voice turn dropped (asr backlog); turn=%s", turn.asr_owner)
            if not turn.queued:
                self._turn_result(turn, None)
        self._report_input()

    def _turn_result(self, turn: object, text: str | None) -> str | None:
        if self._interrupted_turn is turn:
            self._interrupted_turn = None
            return text
        return text or None

    def _report_input(self, text: str | None = None) -> None:
        if self._failed or self._io_stopped:
            return
        idle = not self._input_active
        if idle:
            # 在 ASR 等待窗口内开始的请求也不能因识别结束而恢复旧回复。
            self._obsolete_until = asyncio.get_running_loop().time()
        if self._on_input is not None and (text or idle):
            self._on_input(text, False if idle else None)

    def _finish_turn(self, *, ignore_tail: bool = False, semantic: bool = False) -> None:
        if self._endpoint is not None and self._stream_turn is not None and not self._stream_turn.aborted.done():
            reason = ("recording_limit" if ignore_tail else "early" if semantic else
                      "extended" if self._endpoint.limit > self._end_frames else "default")
            self._stream_turn.last_speech_at = self._endpoint.finish(self._quiet_frames, reason=reason)
        self._speaking = False
        self._ignoring_tail = ignore_tail
        self._discard_gap = False
        self._hot_frames = 0
        if not ignore_tail:
            self._finish_enrollment()
            self._quiet_frames = 0
        if self._streaming is not None:
            if not ignore_tail:
                self._close_stream_turn()
            return
        if self._segment_frames is not None:
            if not ignore_tail:
                self._close_segment_turn()
            return
        recording, self._record = self._record, None
        if recording and self._pending < _MAX_ASR_TURNS:
            pcm = bytes(recording)
            if self._interrupted_turn is recording:
                self._interrupted_turn = pcm
            if ignore_tail:
                self._tail_recording = pcm
            self._enqueue_turn(pcm)
            _LOG.debug("voice turn queued for transcription; pcm_bytes=%d duration_limited=%s pending=%d",
                       len(recording), ignore_tail, self._pending)
        elif recording is not None:
            self._turn_result(recording, None)
            if recording:
                _LOG.warning("voice turn dropped (asr backlog)")
        self._report_input()

    def _detect(self, frames: list[tuple[int, bytes]]) -> list[tuple[bool, bool, bytes]]:
        result = []
        for sequence, pcm in frames:
            missed = sequence != self._last_sequence + 1
            self._last_sequence = sequence
            if missed:
                self._vad.reset()
            result.append((missed, self._vad.probability(pcm) >= self._settings.vad_threshold, pcm))
        return result

    def _log_capture_gap(self) -> None:
        _LOG.warning("voice capture gap; dropping incomplete turn")
        if not _LOG.isEnabledFor(logging.DEBUG):
            return
        live = self._stream_turn
        dropped_turn = (self._record is not None or self._segment_turn is not None
                        or (live is not None and not live.aborted.done()))
        _LOG.debug("voice capture gap details; dropped_turn=%s driver_overflow_events_total=%d"
                   " queue_overwrites_total=%d lock_misses_total=%d invalid_frames_total=%d",
                   dropped_turn, *self._capture.loss_totals())

    def _resolve_opening(self, opening: OpeningAudio | None) -> None:
        if opening is not None:
            self._opening_gate = None
            if opening.frames:
                self._begin_turn(opening)

    def _process(self, missed: bool, hot: bool, pcm: bytes) -> None:
        if self._ignoring_tail:
            # 不再记录尾音，但它仍属于原话轮；缺帧不视为静默。
            if missed:
                # 溢出丢样可能发生在本帧内部，这一帧不算可信静默。
                self._discard_enrollment("capture_gap")
                if self._stream_turn is not None:
                    self._log_capture_gap()
                    self._abort_stream_turn()
                # 封顶后的尾部仍属于同一话轮。保留既有转写策略，但掉帧不能唤醒。
                if self._segment_turn is not None:
                    self._turn_result(self._segment_turn, None)
                if self._tail_recording is not None:
                    self._turn_result(self._tail_recording, None)
                if self._tail_text == "":
                    self._tail_text = None
                self._quiet_frames = 0
                return
            self._quiet_frames = 0 if hot else self._quiet_frames + 1
            self._collect_speaker_frame(hot, pcm)
            if self._quiet_frames >= self._end_frames:
                self._finish_enrollment()
                self._ignoring_tail = False
                self._quiet_frames = 0
                if self._streaming is not None:
                    self._close_stream_turn()
                    return
                if self._segment_frames is not None:
                    self._close_segment_turn()
                    return
                self._tail_recording = None
                text, self._tail_text = self._tail_text, None
                self._report_input(text)
            elif self._quiet_frames == self._segment_frames:
                self._offer_segment()  # 封顶只停录，提前提交仍须达到可信短静默。
            return
        if missed:
            # 采集溢出不能拼接成假的完整话轮；静默后再接纳下一轮。
            if not self._discard_gap:
                self._log_capture_gap()
            self._discard_gap = True
            self._opening_gate = None
            self._discard_enrollment("capture_gap")
            if self._record is not None:
                self._turn_result(self._record, None)
            self._record = None
            self._abort_stream_turn()
            turn, self._segment_turn = self._segment_turn, None
            if turn is not None:
                self._turn_result(turn, None)
                turn.discard()
                request = self._asr_request
                if (request is not None and request.owner is turn.asr_owner
                        and not request.task.done() and not request.task.cancelling()):
                    request.task.cancel()
            self._preroll.clear()
            self._hot_frames = self._quiet_frames = 0
            return  # 缺口可能在本帧内部；不能用它结束话轮或拼入后续录音。
        if not self._speaking:
            if self._opening_gate is not None:
                self._resolve_opening(self._opening_gate.feed(hot, pcm))
                return
            if self._discard_gap:
                self._quiet_frames = 0 if hot else self._quiet_frames + 1
                if self._quiet_frames >= self._end_frames:
                    self._discard_gap = False
                elif self._speaker is not None and self._speaker.can_match():
                    # 缺口不能替待判候选绕过门控、打断播报或将 Runtime 留在收音状态。
                    return
            if not self._discard_gap:
                self._preroll.append(pcm)
            self._hot_frames = self._hot_frames + 1 if hot else 0
            if self._hot_frames >= self._settings.speech_frames:
                gate = (self._speaker.gate(self._end_frames, match_frames=self._speaker_match_frames)
                        if self._speaker and not self._discard_gap else None)
                if gate is None:
                    self._begin_turn()
                else:
                    self._opening_gate = gate
                    opening = gate.prime(self._preroll, self._hot_frames)
                    self._preroll.clear()
                    self._hot_frames = 0
                    self._resolve_opening(opening)
            return
        resumed = hot and self._quiet_frames > 0
        self._quiet_frames = 0 if hot else self._quiet_frames + 1
        self._collect_speaker_frame(hot, pcm)
        limit = self._endpoint.limit if self._endpoint is not None else self._end_frames
        if self._quiet_frames >= limit:
            self._finish_turn()
            return
        self._record_audio(pcm, hot=hot, resumed=resumed)
        if self._quiet_frames == self._segment_frames:
            # 只在首次越过短停顿线时尝试，不重置静默计数，不在同一次停顿中反复补交。
            self._offer_segment()

    async def _watch_device(self, device: AudioDevice) -> None:
        clock = asyncio.get_running_loop().time
        check_at = clock()
        while not self._failed and not self._io_stopped:
            now = clock()
            if now >= check_at:
                try:
                    device.check_active()
                except Exception:
                    self._disable_device(device, "device stream stopped")
                    return
                check_at = now + _DEVICE_CHECK_SECONDS
            remaining = self._capture.stall_remaining()
            if remaining is not None and remaining <= 0:
                self._disable_device(device, "capture PCM stalled")
                return
            # 一个会话计时器兼顾设备状态和采集截止；未启用时也不睡过首帧宽限。
            await asyncio.sleep(min(check_at - clock(), _CAPTURE_STALL_SECONDS if remaining is None else remaining))

    async def _listen(self, device: AudioDevice) -> None:
        while not self._failed and not self._io_stopped:
            frames = self._capture.drain()
            if not frames:
                await asyncio.sleep(0.008)
                continue
            # 独立于端口回调与事件循环，且同一 VAD 实例仅串行执行一个批次。
            try:
                decisions = await asyncio.to_thread(self._detect, frames)
            except Exception:
                self._disable_device(device, "VAD inference failed")
                return
            self._consume_capture_batch(decisions)

    def _consume_capture_batch(self, decisions: list[tuple[bool, bool, bytes]]) -> None:
        for decision in decisions:
            if self._failed or self._io_stopped:
                return
            self._process(*decision)
        if self._endpoint is not None:
            self._poll_endpoint()

    def _poll_endpoint(self) -> None:
        endpoint, turn = self._endpoint, self._stream_turn
        if (endpoint is None or turn is None or not self._speaking or self._failed or self._io_stopped
                or turn.ended.done() or not endpoint.can_poll(self._quiet_frames)):
            return
        sampled_at = self._capture.caught_up_at(self._last_sequence)
        if sampled_at is None:
            return
        cutoff = endpoint.default_cutoff(self._quiet_frames, sampled_at)
        action = endpoint.poll(self._quiet_frames, cutoff, self._previous_confirmed)
        if action == "early":
            if self._capture.try_commit_endpoint(self._last_sequence, turn, cutoff=cutoff):
                self._finish_turn(semantic=True)
            else:
                endpoint.reject_early()

    def _disable_device(self, device: AudioDevice, reason: str) -> None:
        if self._failed or self._io_stopped:
            return
        # 不改走文字，不取消模型或工具；当前回复按已发进度失败收尾。
        self._failed = True
        self._previous_confirmed = ""
        self._close_hotwords()
        self._close_speaker()
        self._speaking = self._ignoring_tail = False
        self._tail_recording = None
        self._tail_text = None
        self._interrupted_turn = None
        self._record = None
        self._segment_turn = None
        self._preroll.clear()
        self._capture.close()
        self._stop_transcription(reason="device_failed")
        self._output.fail()
        if not self._io_stopped and self._on_input is not None:
            self._on_input(None, False)
        _LOG.error("voice device disabled (%s)", reason)
        try:
            device.close()
        except Exception:
            _LOG.warning("voice device could not be closed")

    def _stop_transcription(self, *, reason: str) -> None:
        self._abort_stream_turn(reason=reason)
        if self._stream_in_flight is not None:
            self._stream_in_flight.abort()
        if self._asr_worker is not None and not self._asr_worker.done() and not self._asr_worker.cancelling():
            self._asr_worker.cancel()
        while self._turns:
            waiting = self._turns.popleft()
            if isinstance(waiting, StreamingTurn):
                waiting.abort()
            self._pending -= 1  # 已开始处理的话轮由转写协程的 finally 扣除
        if self._asr_task is not None and not self._asr_task.done() and not self._asr_task.cancelling():
            self._asr_task.cancel()  # 不等待在途请求的取消清理

    def _reap(self, task: asyncio.Task[str]) -> None:
        if not task.cancelled():
            task.exception()
        # 只在任务真正结束后释放（异常回溯可能持有 WAV），不清掉后继任务。
        if self._asr_task is task:
            self._asr_request = None

    def _register_asr(self, request: _AsrRequest, task: asyncio.Task[str]) -> None:
        request.task = task
        self._asr_request = request
        task.add_done_callback(self._reap)

    def _start_file_asr(self, audio: AudioFile, request: _AsrRequest) -> asyncio.Task[str]:
        clock = asyncio.get_running_loop().time

        async def transcribe() -> str:
            try:
                return await self._asr.transcribe(audio)
            finally:
                # 记录适配器实际返回时刻，不用等待方被调度或 done 回调执行的时刻。
                request.finished_at = clock()

        task = asyncio.create_task(transcribe())
        self._register_asr(request, task)
        return task

    @staticmethod
    def _file_transcript(task: asyncio.Task[str]) -> str | None:
        if task.cancelled():
            return None
        try:
            return task.result().strip()
        except AsrError as exc:
            if exc.diagnostic == "asr_empty_transcript" and exc.phase in (None, "finish"):
                return ""
            raise

    async def _recognize(self, recording: bytes) -> str | None:
        if self._asr_task is not None and not self._asr_task.done():
            # 已超时但尚未退出的异常适配器不能阻塞或无限累积外部请求。
            return None
        clock = asyncio.get_running_loop().time
        audio = _wav(recording)
        current = _AsrRequest()
        deadline = clock() + self._asr_timeout
        task = self._start_file_asr(audio, current)
        done, _ = await asyncio.wait((task,), timeout=self._asr_timeout)
        if not done:
            task.cancel()
            _LOG.warning("voice transcription deadline reached")
            return None
        text = self._file_transcript(task)
        # 整轮文件沿用既有有效文本判定；只有新增的空结果唤醒要求 ASR 确认按时结束。
        if text == "" and current.finished_at is not None and current.finished_at >= deadline:
            _LOG.warning("voice transcription deadline reached")
            return None
        return text

    async def _request_segment(self, turn: SegmentedTurn, end: int, *, final: bool, phase: str) -> str | None:
        clock = asyncio.get_running_loop().time
        previous = self._asr_request
        if previous is not None and not previous.task.done():
            if not (final and turn.retry and previous.early and previous.timed_out and previous.owner is turn.asr_owner):
                _LOG.warning("voice segment transcription skipped (ASR busy); phase=%s turn=%s", phase, turn.asr_owner)
                return None
            # 仅同一话轮的提前请求还在退出时，为最终补交保留一段额外预算。
            previous_task = previous.task
            cleanup_deadline = clock() + self._asr_timeout
            previous.waiting_for_retry_cleanup = True
            try:
                await asyncio.wait((previous_task,), timeout=max(0, cleanup_deadline - clock()))
            finally:
                previous.waiting_for_retry_cleanup = False
            if (not previous_task.done()
                    or (previous.finished_at is not None and previous.finished_at >= cleanup_deadline)):
                _LOG.warning("voice final transcription could not start (ASR cancellation pending); turn=%s",
                             turn.asr_owner)
                return None

        audio = _wav(turn.snapshot(end))
        current = _AsrRequest(owner=turn.asr_owner, early=not final)
        deadline = clock() + self._asr_timeout
        task = self._start_file_asr(audio, current)
        await asyncio.wait((task,), timeout=max(0, deadline - clock()))
        if not task.done() or (current.finished_at is not None and current.finished_at >= deadline):
            current.timed_out = True
            if not task.done():
                task.cancel()
            _LOG.warning("voice segment transcription deadline reached; phase=%s turn=%s", phase, turn.asr_owner)
            return None
        return self._file_transcript(task)

    async def _recognize_segment(self, turn: SegmentedTurn, end: int, *, final: bool) -> str | None:
        phase = "final" if final else "early"
        try:
            return await self._request_segment(turn, end, final=final, phase=phase)
        except Exception:
            _LOG.warning("voice segment transcription failed; phase=%s turn=%s", phase, turn.asr_owner)
            return None

    async def _transcribe_segment(self, job: SegmentJob) -> None:
        turn = job.turn
        transcript = None
        explicitly_empty = False
        try:
            if job.early_bytes and not turn.closed and not turn.discarded:
                text = await self._recognize_segment(turn, job.early_bytes, final=False)
                if not turn.discarded:
                    if text:
                        turn.accept(job.early_bytes, text)
                    else:
                        turn.retry = True
            if turn.closed and turn.needs_transcription:
                end = len(turn.pcm)
                text = await self._recognize_segment(turn, end, final=True)
                if text:
                    turn.accept(end, text)
                elif text is None:
                    turn.discard()
                else:
                    explicitly_empty = True
            if turn.closed and not turn.discarded:
                transcript = turn.transcript()
                if transcript is None and explicitly_empty:
                    transcript = ""
        finally:
            turn.queued = False
            self._pending -= 1
        if transcript and turn.endpoint_at is not None and not self._failed and not self._io_stopped:
            ready_at = monotonic()
            _LOG.debug("voice turn transcript ready; turn=%s at_mono_ms=%.0f endpoint_to_transcript_ms=%.0f",
                       turn.asr_owner, ready_at * 1000, (ready_at - turn.endpoint_at) * 1000)
        # 缺帧时话轮可能先被摘除、长静默又先到；最后一项任务退出仍需检查是否已空闲。
        if turn.closed or turn.discarded:
            transcript = self._turn_result(turn, transcript)
        self._report_input(transcript)

    async def _recognize_stream(self, turn: StreamingTurn) -> tuple[str, float] | None:
        streaming = self._streaming
        assert streaming is not None
        start_deadline = turn.opened_at + self._asr_timeout
        previous = self._asr_task
        if previous is not None and not previous.done():
            # 已取消的适配器还没退出：在本轮启动时限内等，不并发另开请求。
            await asyncio.wait((previous, turn.aborted), timeout=max(0, start_deadline - monotonic()),
                                return_when=asyncio.FIRST_COMPLETED)
        if turn.aborted.done():
            return None
        if monotonic() >= start_deadline or (previous is not None and not previous.done()):
            raise TimeoutError

        request = _AsrRequest(owner=turn.id)

        async def recognize() -> str:
            accepting_snapshots = True
            try:
                frames = turn.frames(monotonic)
                with_hotwords = self._streaming_hotwords
                snapshot = self.hotword_snapshot if with_hotwords is not None else None
                if self._streaming_snapshots is not None:
                    def update(transcript: TranscriptSnapshot) -> None:
                        if (accepting_snapshots and self._stream_turn is turn
                                and self._speaking and not turn.ended.done()):
                            assert self._endpoint is not None
                            if turn.first_snapshot_at is None and transcript.text.strip():
                                turn.first_snapshot_at = monotonic()
                            self._endpoint.update(transcript)

                    text = await self._streaming_snapshots(frames, update, snapshot)
                elif with_hotwords is not None and snapshot is not None and (snapshot.chinese or snapshot.english):
                    text = await with_hotwords(frames, snapshot)
                else:
                    text = await streaming.transcribe_stream(frames)
                # 适配器返回即验证；后台消费事后补到的停口或 EOF 不能使结果生效。
                if turn.endpoint_at is None or not turn.exhausted:
                    raise AsrError("asr_premature_result")
                return text
            finally:
                # 适配器失败与收音批次就绪可能同时发生，不能等外层 worker 回收才作废。
                accepting_snapshots = False
                if self._endpoint is not None and self._stream_turn is turn and not turn.ended.done():
                    self._endpoint.reset("asr_failed")
                request.finished_at = monotonic()

        task = asyncio.create_task(recognize())
        self._register_asr(request, task)
        # 只限制首帧被适配器读取的时刻，不把录音时长当作请求时限。
        await asyncio.wait((task, turn.started, turn.aborted), timeout=max(0, start_deadline - monotonic()),
                           return_when=asyncio.FIRST_COMPLETED)
        if turn.aborted.done():
            return None
        if (not turn.started.done() or turn.started.result() >= start_deadline) and not task.done():
            raise TimeoutError
        await asyncio.wait((task, turn.ended), return_when=asyncio.FIRST_COMPLETED)
        if turn.aborted.done():
            return None
        endpoint = turn.endpoint_at
        if endpoint is not None:
            deadline = endpoint + self._asr_timeout
            if not task.done():
                await asyncio.wait((task,), timeout=max(0, deadline - monotonic()))
            if not task.done() or (request.finished_at is not None and request.finished_at >= deadline):
                raise TimeoutError
        if turn.aborted.done():
            return None
        if task.cancelled():
            raise AsrError("asr_adapter_cancelled")
        text = task.result().strip()
        if not turn.started.done() or turn.started.result() >= start_deadline:
            raise TimeoutError
        assert request.finished_at is not None
        return text, request.finished_at

    async def _transcribe_stream(self, turn: StreamingTurn) -> None:
        self._stream_in_flight = turn
        text = None
        ready_at = None
        try:
            result = await self._recognize_stream(turn)
            if result is not None:
                text, ready_at = result
        except TimeoutError:
            _LOG.warning("voice streaming transcription deadline reached; turn=%s reason=asr_timeout", turn.id)
        except Exception as exc:
            # 不记录异常原文；它可能来自服务端响应或携带用户转写内容。
            reason, phase = (exc.diagnostic, exc.phase) if isinstance(exc, AsrError) else ("asr_failed", None)
            _LOG.warning("voice streaming transcription failed; turn=%s reason=%s phase=%s",
                         turn.id, reason, phase or "-")
            if (reason == "asr_empty_transcript" and phase == "finish" and turn.endpoint_at is not None
                    and turn.exhausted and not turn.aborted.done() and turn.started.done()
                    and turn.started.result() < turn.opened_at + self._asr_timeout):
                text = ""
        finally:
            self._stream_in_flight = None
            if not text:
                if self._stream_turn is turn and self._endpoint is not None:
                    self._endpoint.reset("asr_failed")
                turn.abort()
            request = self._asr_request
            if (request is not None and request.owner is turn.id and not request.task.done()
                    and not request.task.cancelling()):
                request.task.cancel()
            self._pending -= 1
        if text and ready_at is not None and turn.endpoint_at is not None and not self._failed and not self._io_stopped:
            _LOG.debug("voice turn transcript ready; turn=%s at_mono_ms=%.0f endpoint_to_transcript_ms=%.0f",
                       turn.id, ready_at * 1000, (ready_at - turn.endpoint_at) * 1000)
            if self._endpoint is not None and _LOG.isEnabledFor(logging.DEBUG):
                _LOG.debug("voice turn latency; turn=%s asr_start_ms=%s first_snapshot_ms=%s "
                           "speech_to_endpoint_ms=%s endpoint_to_transcript_ms=%s speech_to_transcript_ms=%s",
                           turn.id,
                           elapsed_ms(turn.opened_at, turn.started.result()),
                           elapsed_ms(turn.opened_at, turn.first_snapshot_at),
                           elapsed_ms(turn.last_speech_at, turn.endpoint_at),
                           elapsed_ms(turn.endpoint_at, ready_at), elapsed_ms(turn.last_speech_at, ready_at))
        self._report_input(self._turn_result(turn, text))

    async def _transcribe(self) -> None:
        clock = asyncio.get_running_loop().time
        while not self._failed and not self._io_stopped:
            while not self._turns:
                self._turns_ready.clear()
                await self._turns_ready.wait()
            recording = self._turns.popleft()
            if isinstance(recording, StreamingTurn):
                await self._transcribe_stream(recording)
                del recording
                continue
            if isinstance(recording, SegmentJob):
                await self._transcribe_segment(recording)
                del recording
                continue
            started = clock()
            try:
                text = await self._recognize(recording)
            except Exception:
                _LOG.warning("voice transcription failed")
                text = None
            finally:
                waiting_for_tail = recording is self._tail_recording
                if waiting_for_tail:
                    self._tail_recording = None
                self._pending -= 1
            text = self._turn_result(recording, text)
            del recording  # 等待下一轮入队期间不保留本轮 PCM。
            if text and not self._failed and not self._io_stopped:
                _LOG.debug("voice transcription ready; chars=%d elapsed_ms=%.0f", len(text), (clock() - started) * 1000)
            if waiting_for_tail:
                # 只有这个封顶话轮的转写等静默；较早话轮仍按序交接。
                self._tail_text = text
            else:
                self._report_input(text)

    @asynccontextmanager
    async def connected(self, device: AudioDevice, on_input: VoiceInput, *,
                        capture_enabled: bool = True, wait_for_cleanup: bool = True) -> AsyncIterator[None]:
        if self._opened or self._closed:
            raise VoiceSetupError("voice_already_started")
        if device.input_format != AudioFormat(INPUT_RATE):
            raise VoiceSetupError("voice_input_device_format_mismatch")
        if device.output_format != AudioFormat(self._settings.output_sample_rate):
            raise VoiceSetupError("voice_output_device_format_mismatch")
        self._opened = True
        self._on_input = on_input
        try:
            device.start(self._capture.push, self._output.render)
            if capture_enabled:
                self.enable_capture()
            async with asyncio.TaskGroup() as group:
                watchdog = group.create_task(self._watch_device(device))
                listener = group.create_task(self._listen(device))
                self._asr_worker = group.create_task(self._transcribe())
                try:
                    yield
                finally:
                    self.stop_io()
                    watchdog.cancel()
                    listener.cancel()
        finally:
            self._on_input = None
            self._closed = True
            self._close_hotwords()
            self._record = None
            self._segment_turn = None
            self._preroll.clear()
            self._capture.close()
            # 关闭音频 I/O，再收尾未交付的输出与仍在清理的请求。
            try:
                device.close()
            finally:
                # 动态来电不等待旧网络适配器退出；任务保留自己的结果回收回调。
                await self._output.close(wait_for_cleanup=wait_for_cleanup)
                if wait_for_cleanup and self._asr_task is not None and not self._asr_task.done():
                    await asyncio.wait((self._asr_task,), timeout=1)
