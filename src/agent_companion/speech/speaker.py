"""飞书通话的本地说话人匹配；音频片段和声纹仅在进程中短暂保留。"""

from __future__ import annotations

import asyncio
from array import array
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
import logging
from math import isfinite, sqrt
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
_MATCH_FRAMES = silence_frames(1)
_MATCH_SPAN = silence_frames(1.4)
_MATCH_STRIDE = silence_frames(0.25)
# 保持回放（含前导和等待推理时新增的帧）短于流式 ASR 的 2 秒发送缓冲。
_MATCH_LAG = 9  # 288 ms
_MIN_TURN = silence_frames(2)
_ENROLLMENT_TAIL = silence_frames(0.32)
_MAX_TURN = 4 * INPUT_RATE // INPUT_FRAMES
_MIN_TOTAL_SECONDS = 10
_MIN_TOTAL = silence_frames(_MIN_TOTAL_SECONDS)
_MIN_TURNS = 3
_MAX_TURNS = 8  # 矛盾样本随窗口自然淘汰。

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
        _LOG.debug("speaker comparison; stage=%s score=%s threshold=%.4f decision=%s reason=%s",
                   stage, "-" if score is None else f"{score:.4f}", threshold, decision, reason)


def _coherent(left: Embedding, right: Embedding, threshold: float, *, stage: str) -> bool:
    score = _similarity(left, right) if len(left) == len(right) else None
    accepted = score is not None and score >= threshold
    _log_comparison(stage, threshold, "accept" if accepted else "reject",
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
    embedding: Embedding | None = field(repr=False)  # None 表示同轮内不一致，不计时长。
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

    def change_authorization(self, enabled: bool) -> None:
        if self.authorization is not enabled:
            self.authorization = enabled
            self.revision += 1
            self.effective = False

    def clear(self) -> None:
        self.revision += 1
        self.template = None
        self.effective = False
        self._samples.clear()

    def log_enrollment(self, outcome: str, frames: int) -> None:
        if _LOG.isEnabledFor(logging.INFO):
            samples = [s for s in self._samples if s.embedding is not None]
            _LOG.info("speaker enrollment; outcome=%s turn_seconds=%.2f collected_turns=%d/%d "
                      "collected_seconds=%.2f/%d template_ready=%s", outcome, frames * INPUT_FRAMES / INPUT_RATE,
                      len(samples), _MIN_TURNS, sum(s.frames for s in samples) * INPUT_FRAMES / INPUT_RATE,
                      _MIN_TOTAL_SECONDS, self.template is not None)

    def add(self, sample: _Sample) -> None:
        self._samples.append(sample)
        if sample.embedding is None:
            self.log_enrollment("mixed_within_turn", sample.frames)
            return
        embeddings = [s.embedding for s in self._samples if s.embedding is not None]
        total_frames = sum(s.frames for s in self._samples if s.embedding is not None)
        if len(embeddings) < _MIN_TURNS or total_frames < _MIN_TOTAL:
            self.log_enrollment("collected", sample.frames)
            return
        # 不按时长多数投票；看到矛盾的采样，需等近期连续同簇话轮重新达标。
        if len(embeddings) != len(self._samples):
            self.log_enrollment("mixed_in_recent_turns", sample.frames)
            return
        if not all(_coherent(left, right, self._threshold, stage="enrollment_across_turns")
                   for i, left in enumerate(embeddings) for right in embeddings[:i]):
            self.log_enrollment("inconsistent_across_turns", sample.frames)
            return
        self.template = _normalize(tuple(map(sum, zip(*embeddings))))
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
    """对整轮有效人声持续抽取定长向量，不保存整轮音频或向量列表。"""

    def __init__(self, call: CallSpeaker, revision: int) -> None:
        self._call, self.revision = call, revision
        self._frames: list[bytes] = []
        self._tail: tuple[bytes, ...] = ()
        self._total = 0
        self._job: asyncio.Task[Embedding | None] | None = None
        self._anchor: Embedding | None = None
        self._previous: Embedding | None = None
        self._sum: Embedding | None = None
        self._ended = self._discarded = self._mixed = False

    def discard(self, *, reason: str | None = None) -> None:
        if reason is not None and not self._discarded:
            self._call.profile.log_enrollment(reason, self._total)
        self._discarded = True
        self._frames.clear()
        self._tail = ()
        self._anchor = self._previous = self._sum = None
        self._job = None  # 不取消 native 推理；迟到结果失去写入资格。

    def _valid(self) -> bool:
        return not self._discarded and self._call.valid(self.revision) and self._call.profile.template is None

    def append(self, pcm: bytes) -> None:
        if self._ended or self._mixed or not self._valid():
            return
        self._total = min(self._total + 1, _MAX_TURN)
        self._frames.append(pcm)
        if len(self._frames) == _MATCH_FRAMES:
            frames = tuple(self._frames)
            self._frames.clear()
            self._tail = frames[-(_ENROLLMENT_TAIL - 1):]
            self._submit(frames)

    def _submit(self, frames: tuple[bytes, ...]) -> None:
        # 每轮最多一个在途片段；下一段已满时还在推理，整轮不计而不是跳过中间。
        if self._job is not None and self._job.done():
            self._complete(self._job)
        if not self._valid() or self._mixed:
            return
        job = self._call.extract(frames) if self._job is None else None
        if job is None:
            self.discard(reason="inference_busy")
            return
        self._job = job
        job.add_done_callback(self._complete)

    def _complete(self, job: asyncio.Task[Embedding | None]) -> None:
        if self._job is not job:
            return
        self._job = None
        vector = job.result() if not job.cancelled() else None
        if not self._valid():
            self.discard(reason="invalidated")
            return
        if vector is None:
            self.discard(reason="embedding_unavailable")
            return
        if self._anchor is None:
            self._anchor = self._previous = self._sum = vector
        else:
            assert self._previous is not None and self._sum is not None
            # 固定首段锚点防止渐变漂移，再与相邻段核对边界。
            threshold = self._call.threshold
            if (not _coherent(self._anchor, vector, threshold, stage="enrollment_anchor")
                    or not _coherent(self._previous, vector, threshold, stage="enrollment_adjacent")):
                self._mixed = True
                self._frames.clear()
                self._tail = ()
            else:
                self._previous = vector
                self._sum = tuple(a + b for a, b in zip(self._sum, vector, strict=True))
        if self._ended:
            self._settle()

    def finish(self) -> None:
        self._ended = True
        if not self._valid():
            self.discard(reason="invalidated")
        elif self._total < _MIN_TURN:
            self.discard(reason="too_short")
        elif self._job is None:
            self._settle()

    def _settle(self) -> None:
        if self._frames:
            # 短尾优先单独检测；不足最短窗时仅取紧邻前段的最少几帧补齐。
            missing = _ENROLLMENT_TAIL - len(self._frames)
            frames = (*(self._tail[-missing:] if missing > 0 else ()), *self._frames)
            self._frames.clear()
            self._tail = ()
            self._submit(frames)
            return
        profile = self._call.profile
        if self._mixed:
            profile.add(_Sample(None, self._total))
        elif self._sum is not None and (embedding := _normalize(self._sum)) is not None:
            profile.add(_Sample(embedding, self._total))
        else:
            self.discard(reason="embedding_unavailable")
        self.discard()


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

    def gate(self, end_frames: int) -> OpeningGate | None:
        profile = self.profile
        if not self.can_match() or profile.template is None:
            return None
        return OpeningGate(self, profile.revision, profile.template, end_frames)

    def compare(self, pcm: bytes, template: Embedding) -> asyncio.Task[float | None] | None:
        return self._service.submit(lambda: self._service.match(pcm, template))

    def decision(self, revision: int, score: float | None) -> bool | None:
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
        return score >= self.threshold


@dataclass(slots=True)
class _Window:
    first: int
    last: int
    job: asyncio.Task[float | None]


class OpeningGate:
    """开口前只暂存帧；拒绝后用最近人声继续滚动，不依赖两人间的静音。"""

    def __init__(self, call: CallSpeaker, revision: int, template: Embedding, end_frames: int) -> None:
        self._call, self._revision, self._template = call, revision, template
        self._end_frames = end_frames
        self._frames: deque[tuple[int, bool, bytes]] = deque(maxlen=_MATCH_SPAN + _MATCH_LAG + 3)
        self._hot: deque[int] = deque(maxlen=_MATCH_FRAMES)
        self._position = self._quiet = 0
        self._window: _Window | None = None
        self._rejected_at = 0
        self._long = False

    def _audio(self, start: int) -> tuple[AudioFrame, ...]:
        return tuple((hot, pcm) for index, hot, pcm in self._frames if index >= start)

    def _uncertain(self, start: int) -> tuple[AudioFrame, ...] | None:
        if self._rejected_at:
            if not self._hot or self._hot[-1] <= self._rejected_at:
                return None
            start = max(start, self._rejected_at + 1)
        return self._audio(start)

    def feed(self, hot: bool, pcm: bytes) -> tuple[AudioFrame, ...] | None:
        """None 继续等帧；空元组拒绝整轮；非空元组进入原有收音管线。"""
        self._position += 1
        here = self._position
        self._frames.append((here, hot, pcm))
        if hot:
            self._hot.append(here)
        self._quiet = 0 if hot else self._quiet + 1
        ended = bool(self._hot) and self._quiet >= self._end_frames
        if not self._call.valid(self._revision):
            return self._uncertain(1) or (() if ended else None)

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
                accepted = self._call.decision(self._revision, score)
                decision = "accept" if accepted is True else "reject" if accepted is False else "uncertain"
                if accepted is None and reason == "compared":
                    reason = "invalidated"
                _log_comparison("matching", self._call.threshold, decision, reason, score)
                if self._call.closed:
                    return ()
                if accepted is True:
                    return self._audio(window.first)
                if accepted is False:
                    self._rejected_at = window.last
                else:
                    # 只让明确拒绝推进边界；结果到达时可以已静音，判断的是边界后的人声。
                    buffered = self._uncertain(window.first)
                    if buffered:
                        return buffered
            else:
                return None

        if ended:
            if self._long or self._rejected_at:
                return ()
            _log_comparison("matching", self._call.threshold, "accept", "short_turn")
            return self._audio(1)
        if not hot or len(self._hot) < _MATCH_FRAMES or here - self._rejected_at < _MATCH_STRIDE:
            return None
        self._long = True
        first = self._hot[0]
        if here - first >= _MATCH_SPAN:
            # 有效帧过于稀疏，无法在近期确认说话人。
            _log_comparison("matching", self._call.threshold, "accept", "sparse_speech")
            return self._audio(max(here - _MATCH_SPAN, self._rejected_at + 1))
        # 首次判定保留 64ms 前导；滚动判定只交接命中窗口与推理期间的新帧。
        start = first if self._rejected_at else max(1, first - 2)
        audio = self._audio(first)
        job = self._call.compare(b"".join(frame for voiced, frame in audio if voiced), self._template)
        if job is None:
            buffered = self._uncertain(start)
            _log_comparison("matching", self._call.threshold, "accept" if buffered else "uncertain", "inference_busy")
            return buffered
        self._window = _Window(start, here, job)
        return None
