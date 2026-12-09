"""飞书通话的本地说话人匹配；音频片段和声纹仅在进程中短暂保留。"""

from __future__ import annotations

import asyncio
from array import array
from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
import logging
from math import isfinite, nextafter, sqrt
from pathlib import Path
from sys import byteorder
from typing import TYPE_CHECKING, TypeVar

from .vad import INPUT_FRAMES, INPUT_RATE, silence_frames

if TYPE_CHECKING:
    from ..protocol import ChannelUser
    from ..storage.sqlite import History

_LOG = logging.getLogger(__name__)
CAMPP_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
_CAMPP_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
_MATCH_SPAN = 2 * INPUT_RATE // INPUT_FRAMES  # 只取落在最近 2 秒内的完整帧。
_MATCH_STRIDE = silence_frames(0.25)
# 含前导和推理期间新增帧的补送音频仍短于流式 ASR 的 5 秒发送缓冲。
_MATCH_LAG = 9  # 288 ms
_MATCH_REJECT_LIMIT = 3
_MATCH_THRESHOLD_INCREASE = 0.1
_MAX_MATCH_THRESHOLD = nextafter(1.0, 0.0)
_MIN_TURN = silence_frames(2)
_MAX_TURN = 4 * INPUT_RATE // INPUT_FRAMES
_MIN_TOTAL_SECONDS = 10
_MIN_TOTAL = silence_frames(_MIN_TOTAL_SECONDS)
_MIN_TURNS = 3
_MAX_TURNS = 8
_ENROLLMENT_REJECT_LIMIT = 2

Embedding = tuple[float, ...]
AudioFrame = tuple[bool, bytes]
_T = TypeVar("_T")


def _normalize(values: Sequence[float]) -> Embedding | None:
    norm = sqrt(sum(value * value for value in values))
    if not isfinite(norm) or norm <= 0:
        return None
    return tuple(value / norm for value in values)


def _similarity(left: Embedding, right: Embedding) -> float:
    if len(left) != len(right):
        raise ValueError("speaker embedding dimension changed")
    return sum(a * b for a, b in zip(left, right))


def _log_comparison(stage: str, threshold: float, decision: str, reason: str, score: float | None = None) -> None:
    if _LOG.isEnabledFor(logging.DEBUG):
        # 通话门槛可能接近 1，保留实际比较值，避免四舍五入成 1。
        threshold_text = str(threshold) if stage == "matching" else f"{threshold:.4f}"
        _LOG.debug("speaker comparison; stage=%s score=%s threshold=%s decision=%s reason=%s",
                   stage, "-" if score is None else f"{score:.4f}", threshold_text, decision, reason)


def _matches_enrollment_sample(left: Embedding, right: Embedding, threshold: float) -> bool:
    score = _similarity(left, right) if len(left) == len(right) else None
    accepted = score is not None and score >= threshold
    _log_comparison("enrollment_across_turns", threshold, "accept" if accepted else "reject",
                    "compared" if score is not None else "dimension_mismatch", score)
    return accepted


def _clear_pcm(pcm: bytes) -> bool:
    # 先排除过低电平或明显削波。仅处理已被 Silero 判为人声的帧。
    samples = array("h", pcm)
    if byteorder != "little":
        samples.byteswap()
    if not samples:
        return False
    return (sum(sample * sample for sample in samples) >= len(samples) * 128**2
            and sum(abs(sample) >= 32760 for sample in samples) * 100 < len(samples))


class CampPlus:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._embed: Callable[[bytes], Embedding | None] | None = None
        self._unavailable = False

    def _load(self) -> Callable[[bytes], Embedding | None]:
        if self._path.name != CAMPP_MODEL or not self._path.is_file():
            raise FileNotFoundError("missing selected CAM++ model")
        with self._path.open("rb") as model:
            digest = file_digest(model, "sha256").hexdigest()
        if digest != _CAMPP_SHA256:
            raise ValueError("unexpected CAM++ model digest")
        import numpy as np
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self._path), num_threads=1, debug=False, provider="cpu")
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

        def embed(pcm: bytes) -> Embedding | None:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            stream = extractor.create_stream()
            stream.accept_waveform(INPUT_RATE, samples)
            stream.input_finished()
            if not extractor.is_ready(stream):
                return None
            return _normalize(tuple(map(float, extractor.compute(stream))))

        return embed

    def __call__(self, pcm: bytes) -> Embedding | None:
        """由串行工作线程调用；未安装或权重不可读时保留普通收音。"""
        if self._unavailable:
            return None
        if self._embed is None:
            try:
                self._embed = self._load()
            except Exception as exc:
                self._unavailable = True
                _LOG.warning("CAM++ unavailable; using ordinary VAD (error_type=%s)", type(exc).__name__)
                return None
        return self._embed(pcm)


@dataclass(frozen=True, slots=True)
class _Sample:
    embedding: Embedding = field(repr=False)
    frames: int


@dataclass(slots=True)
class SpeakerProfile:
    authorization: bool | None
    _threshold: float
    revision: int = 0
    prompted: bool = False
    effective: bool = False
    template: Embedding | None = field(default=None, repr=False)
    _samples: deque[_Sample] = field(default_factory=lambda: deque(maxlen=_MAX_TURNS), repr=False)
    _consecutive_rejections: int = field(default=0, init=False)

    def change_authorization(self, enabled: bool) -> None:
        if self.authorization is not enabled:
            self.authorization = enabled
            self.revision += 1
            self.effective = False
            self._consecutive_rejections = 0

    def clear(self) -> None:
        self.revision += 1
        self.template = None
        self.effective = False
        self._samples.clear()
        self._consecutive_rejections = 0

    def log_enrollment(self, outcome: str, frames: int) -> None:
        if _LOG.isEnabledFor(logging.INFO):
            _LOG.info("speaker enrollment; outcome=%s turn_seconds=%.2f collected_turns=%d/%d "
                      "collected_seconds=%.2f/%d template_ready=%s consecutive_rejections=%d/%d",
                      outcome, frames * INPUT_FRAMES / INPUT_RATE, len(self._samples), _MIN_TURNS,
                      sum(s.frames for s in self._samples) * INPUT_FRAMES / INPUT_RATE,
                      _MIN_TOTAL_SECONDS, self.template is not None,
                      self._consecutive_rejections, _ENROLLMENT_REJECT_LIMIT)

    def add(self, sample: _Sample) -> None:
        if not all(_matches_enrollment_sample(sample.embedding, old.embedding, self._threshold)
                   for old in self._samples):
            self._consecutive_rejections += 1
            self.log_enrollment("inconsistent_across_turns", sample.frames)
            if self._consecutive_rejections >= _ENROLLMENT_REJECT_LIMIT:
                self._samples.clear()
                self._consecutive_rejections = 0
                self.log_enrollment("pool_reset", sample.frames)
            return
        self._consecutive_rejections = 0
        self._samples.append(sample)
        if len(self._samples) < _MIN_TURNS or sum(s.frames for s in self._samples) < _MIN_TOTAL:
            self.log_enrollment("collected", sample.frames)
            return
        self.template = _normalize(tuple(map(sum, zip(*(s.embedding for s in self._samples)))))
        self.log_enrollment("template_ready" if self.template is not None else "template_unavailable", sample.frames)
        self._samples.clear()


class SpeakerProfiles:
    """单个已核验飞书账号的联系人状态和串行本地模型；由事件循环持有。"""

    def __init__(self, history: History, account: str, *, threshold: float,
                 embed: Callable[[bytes], Embedding | None]) -> None:
        self._history, self._account = history, account
        self._profiles: dict[str, SpeakerProfile] = {}
        self.threshold, self._embed = threshold, embed
        self._job: asyncio.Task | None = None
        self._warned = False

    @staticmethod
    def _peer(user: ChannelUser) -> str:
        return sha256(user.key.encode()).hexdigest()

    def profile(self, user: ChannelUser) -> SpeakerProfile:
        peer = self._peer(user)
        profile = self._profiles.get(peer)
        if profile is None:
            profile = self._profiles[peer] = SpeakerProfile(
                self._history.feishu_speaker_authorization(self._account, peer), self.threshold)
        return profile

    def authorize(self, user: ChannelUser, enabled: bool) -> SpeakerProfile:
        profile = self.profile(user)
        self._history.set_feishu_speaker_authorization(self._account, self._peer(user), enabled)
        profile.change_authorization(enabled)
        return profile

    def call(self, user: ChannelUser, on_effective: Callable[[], None], *,
             still_bound: Callable[[], bool] = lambda: True) -> CallSpeaker:
        return CallSpeaker(self, self.profile(user), on_effective, still_bound)

    def submit(self, operation: Callable[[], _T | None]) -> asyncio.Task[_T | None] | None:
        # 不让待推理 PCM 排队，也不因挂断取消 to_thread 后并行进入同一 native extractor。
        if self._job is not None and not self._job.done():
            return None

        def run() -> _T | None:
            try:
                return operation()
            except Exception as exc:
                if not self._warned:
                    self._warned = True
                    _LOG.warning("CAM++ inference unavailable; allowing ordinary speech (error_type=%s)",
                                 type(exc).__name__)
                return None

        job = asyncio.create_task(asyncio.to_thread(run))
        self._job = job
        job.add_done_callback(self._release_job)
        return job

    def _release_job(self, job: asyncio.Task) -> None:
        if self._job is job:
            self._job = None

    def extract(self, pcm: bytes) -> Embedding | None:
        if not _clear_pcm(pcm):
            _LOG.debug("speaker embedding skipped; reason=low_level_or_clipping")
            return None
        return self._embed(pcm)

    def match(self, pcm: bytes, template: Embedding) -> float | None:
        embedding = self.extract(pcm)
        return _similarity(template, embedding) if embedding is not None else None


class EnrollmentTurn:
    """暂存最多四秒有效人声；话轮结束后只提取一次向量。"""

    def __init__(self, call: CallSpeaker, revision: int) -> None:
        self._call, self.revision = call, revision
        self._frames: list[bytes] = []
        self._finished = False

    def discard(self, *, reason: str) -> None:
        if self._finished:
            return
        self._finished = True
        self._call.profile.log_enrollment(reason, len(self._frames))
        self._frames.clear()

    def _valid(self) -> bool:
        return self._call.valid(self.revision) and self._call.profile.template is None

    def append(self, pcm: bytes) -> None:
        if not self._finished and len(self._frames) < _MAX_TURN and self._valid():
            self._frames.append(pcm)

    def finish(self) -> None:
        if self._finished:
            return
        if not self._valid():
            self.discard(reason="invalidated")
            return
        count = len(self._frames)
        if count < _MIN_TURN:
            self.discard(reason="too_short")
            return
        self._finished = True
        job = self._call.extract(tuple(self._frames))
        self._frames.clear()
        if job is None:
            self._call.profile.log_enrollment("inference_busy", count)
        else:
            job.add_done_callback(lambda done: self._complete(done, count))

    def _complete(self, job: asyncio.Task[Embedding | None], count: int) -> None:
        profile = self._call.profile
        if not self._valid():
            profile.log_enrollment("invalidated", count)
            return
        vector = job.result() if not job.cancelled() else None
        if vector is None:
            profile.log_enrollment("embedding_unavailable", count)
        else:
            profile.add(_Sample(vector, count))


class CallSpeaker:
    def __init__(self, service: SpeakerProfiles, profile: SpeakerProfile, on_effective: Callable[[], None],
                 still_bound: Callable[[], bool]) -> None:
        self._service, self.profile, self._on_effective = service, profile, on_effective
        self._still_bound = still_bound
        self._closed = False

    @property
    def threshold(self) -> float:
        return self._service.threshold

    def close(self) -> None:
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    def valid(self, revision: int) -> bool:
        return not self._closed and self.profile.authorization is True and self.profile.revision == revision

    def enrollment(self) -> EnrollmentTurn | None:
        profile = self.profile
        if self.valid(profile.revision) and profile.template is None:
            return EnrollmentTurn(self, profile.revision)
        return None

    def can_match(self) -> bool:
        profile = self.profile
        return self.valid(profile.revision) and profile.template is not None

    def extract(self, frames: tuple[bytes, ...]) -> asyncio.Task[Embedding | None] | None:
        return self._service.submit(lambda: self._service.extract(b"".join(frames)))

    def gate(self, end_frames: int, *, match_frames: int) -> OpeningGate | None:
        profile = self.profile
        if not self.can_match() or profile.template is None:
            return None
        return OpeningGate(self, profile.revision, profile.template, end_frames, match_frames)

    def compare(self, pcm: bytes, template: Embedding) -> asyncio.Task[float | None] | None:
        return self._service.submit(lambda: self._service.match(pcm, template))

    def decision(self, revision: int, score: float | None, *, threshold: float) -> bool | None:
        if score is None or not isfinite(score) or not self.valid(revision):
            return None
        if not self.profile.effective:
            if not self._still_bound():
                self.close()
                return None
            if not self.valid(revision):  # 窗口检查可同步结束通话或使本轮版本失效。
                return None
            self.profile.effective = True
            self._on_effective()
        return score >= threshold


@dataclass(slots=True)
class _Window:
    first: int
    last: int
    job: asyncio.Task[float | None]


@dataclass(frozen=True, slots=True)
class OpeningAudio:
    frames: tuple[AudioFrame, ...] = ()
    lead_in: bytes = b""  # 仅提交转写，不参与话轮判定。


class OpeningGate:
    """开口前只暂存帧；拒绝后用最近人声继续滚动，不依赖两人间的静音。"""

    def __init__(self, call: CallSpeaker, revision: int, template: Embedding,
                 end_frames: int, match_frames: int) -> None:
        self._call, self._revision, self._template = call, revision, template
        self._end_frames, self._match_frames = end_frames, match_frames
        self._frames: deque[tuple[int, bool, bytes]] = deque(maxlen=_MATCH_SPAN + _MATCH_LAG + 3)
        self._hot: deque[int] = deque(maxlen=match_frames)
        self._position = self._quiet = 0
        self._window: _Window | None = None
        self._rejected_at = self._last_attempt = self._reject_count = 0
        self._reported_sparse = False

    @property
    def _threshold(self) -> float:
        base = self._call.threshold
        if self._reject_count < _MATCH_REJECT_LIMIT:
            return base
        return min(base + _MATCH_THRESHOLD_INCREASE, _MAX_MATCH_THRESHOLD)

    def _audio(self, start: int) -> tuple[AudioFrame, ...]:
        return tuple((hot, pcm) for index, hot, pcm in self._frames if index >= start)

    def _uncertain(self, start: int) -> tuple[AudioFrame, ...] | None:
        if self._rejected_at:
            if not self._hot or self._hot[-1] <= self._rejected_at:
                return None
            start = max(start, self._rejected_at + 1)
        return self._audio(start)

    def _append(self, hot: bool, pcm: bytes) -> None:
        self._position += 1
        self._frames.append((self._position, hot, pcm))
        if hot:
            self._hot.append(self._position)
        self._quiet = 0 if hot else self._quiet + 1

    def prime(self, frames: Collection[bytes], speech_frames: int) -> OpeningAudio | None:
        """整个预录缓存只判定一次，推理等待仅从真实开口判定后算起。"""
        opening_at = len(frames) - speech_frames + 1
        for index, pcm in enumerate(frames, 1):
            self._append(index >= opening_at, pcm)
        return self._evaluate(opening_at=opening_at)

    def feed(self, hot: bool, pcm: bytes) -> OpeningAudio | None:
        """None 继续等帧；没有 frames 的结果拒绝整轮。"""
        self._append(hot, pcm)
        return self._evaluate()

    def _evaluate(self, *, opening_at: int | None = None) -> OpeningAudio | None:
        here = self._position
        ended = bool(self._hot) and self._quiet >= self._end_frames
        if not self._call.valid(self._revision):
            buffered = self._uncertain(1)
            return OpeningAudio(buffered or ()) if buffered or ended else None

        window = self._window
        if window is not None:
            if window.job.done() or here - window.last >= _MATCH_LAG or ended:
                self._window = None
                if here - window.last > _MATCH_LAG or not window.job.done():
                    score, reason = None, "result_late"
                elif window.job.cancelled():
                    score, reason = None, "result_cancelled"
                else:
                    score = window.job.result()
                    reason = "compared" if score is not None and isfinite(score) else "score_unavailable"
                threshold = self._threshold
                accepted = self._call.decision(self._revision, score, threshold=threshold)
                decision = "accept" if accepted is True else "reject" if accepted is False else "uncertain"
                if accepted is None and reason == "compared":
                    reason = "invalidated"
                _log_comparison("matching", threshold, decision, reason, score)
                if self._call.closed:
                    return OpeningAudio()
                if accepted is True:
                    lead_in = b""
                    if self._rejected_at:
                        # 首次不确定会直接放行；只有曾明确拒绝才可能滚动至后续命中。
                        start = window.first - self._match_frames
                        lead_in = b"".join(pcm for index, _, pcm in self._frames if start <= index < window.first)
                    return OpeningAudio(self._audio(window.first), lead_in)
                if accepted is False:
                    self._rejected_at = window.last
                    self._reject_count += 1
                elif not self._rejected_at:
                    return OpeningAudio(self._audio(window.first))
            else:
                return None

        if ended:
            if len(self._hot) < self._match_frames:
                _log_comparison("matching", self._threshold, "reject", "insufficient_speech")
            return OpeningAudio()
        if (self._quiet or len(self._hot) < self._match_frames
                or (self._last_attempt and here - self._last_attempt < _MATCH_STRIDE)):
            return None
        first = self._hot[0]
        if here - first >= _MATCH_SPAN:
            # 有效帧过于稀疏，无法在近期确认说话人。
            if self._rejected_at:
                if not self._reported_sparse:
                    _log_comparison("matching", self._threshold, "uncertain", "sparse_after_reject")
                    self._reported_sparse = True
                return None  # 已明确拒绝，只等新的有效比对，不能用兜底重新开口。
            _log_comparison("matching", self._threshold, "accept", "sparse_speech")
            return OpeningAudio(self._audio(here - _MATCH_SPAN))
        # 首次判定保留 64ms 前导；滚动判定按命中窗口回放话轮，另补转写前导。
        self._reported_sparse = False
        self._last_attempt = here
        start = first if self._rejected_at else max(1, (opening_at or first) - 2)
        audio = self._audio(first)
        job = self._call.compare(b"".join(frame for voiced, frame in audio if voiced), self._template)
        if job is None:
            _log_comparison("matching", self._threshold, "uncertain" if self._rejected_at else "accept",
                            "inference_busy")
            return None if self._rejected_at else OpeningAudio(self._audio(start))
        self._window = _Window(start, here, job)
        return None
