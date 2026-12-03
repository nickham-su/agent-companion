"""单 Session 的运行循环；网络、通道和工具运行在同一 asyncio 事件循环。"""

import asyncio
from asyncio import sleep
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack, aclosing
from dataclasses import dataclass, replace
from itertools import islice
import logging
from sqlite3 import OperationalError
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

from ..config import RuntimeSettings
from ..model_diagnostics import ModelRequestDiagnostics, failure_category
from ..protocol import (AgentReply, AssistantPartsReady, Channel, DeliveryStatus, FeishuContactInput, InputUsage,
                        Message, MessageDelivery, Model, ModelClosing, ModelError, Part, Receipt, Reasoning,
                        ReplyDelivery, ReplyInfo, ReplyStream,
                        SelectableChannel, Text, TextDelta, ToolCall, ToolReady, UserSource, VoiceOpening, validate_deliveries)
from ..storage.sqlite import Agent, History, ReplyOutcome, RetryableInputWrite, is_sqlite_lock_error
from ..workspace import Workspace
from .compaction import Compactions
from .context import Context, PreparedContext, RunStart
from .end_run import END_RUN_ACCEPTED, END_RUN_TOOL_NAME
from .model_deadline import ModelDeadline, model_deadline_at
from .speaker_tools import SPEAKER_MUTATION_TOOLS, STATUS as SPEAKER_STATUS
from .sqlite_access import SQLiteAccess
from .tools import TOOL_CANCELLED, ToolContext, Tools


_LOG = logging.getLogger(__name__)
_FreshInputs = dict[int, tuple[FeishuContactInput | None, VoiceOpening | None]]
_DELIVERY_TIMEOUT = 120  # 无播放进展语义的回执通道（例如离线控制台）
_MAX_RETIRED_MODELS = 2
_MODEL_RETRY_BUDGET = 600
_MODEL_RETRY_INITIAL_DELAY = 1
_MODEL_RETRY_MAX_DELAY = 30
_MODEL_CLOSE_GRACE = 1.0  # 关停只等待已退役的模型任务自行完成，不再次取消。
_REPLY_REQUIRED = '{"error":"reply_required","message":"必须先回应用户再调用工具"}'


def _settled_parts(visible: str, calls: Sequence[ToolCall], results: dict[str, str],
                   ordered: tuple[Part, ...] | None) -> tuple[Part, ...]:
    """将确认前缀和已派发的调用填到适配器给出的原始位置。"""
    pending = {call.id: call for call in calls}
    if ordered is None:
        return ((Text(visible),) if visible else ()) + tuple(
            replace(call, result=results.get(call.id)) for call in calls)
    parts: list[Part] = []
    offset = 0
    for part in ordered:
        if isinstance(part, Text):
            text = visible[offset:offset + len(part.text)]
            offset += len(part.text)
            if text:
                # 部分送达时不能使用原生条目 ID 引用未送达的剩余正文。
                parts.append(part if text == part.text else Text(text))
        elif isinstance(part, ToolCall):
            if (call := pending.pop(part.id, None)) is not None:
                parts.append(replace(call, result=results.get(call.id)))
        elif isinstance(part, Reasoning):
            parts.append(part)
    if offset < len(visible):
        parts.append(Text(visible[offset:]))
    parts.extend(replace(call, result=results.get(call.id)) for call in pending.values())
    return tuple(parts)


def _is_human_message(message: Message) -> bool:
    return message.kind == "user" and message.source == UserSource("human")


class _InputWriteFailed(Exception):
    """输入未确认落库，与已落库后的执行或回复失败区分。"""


class _ToolCallWriteFailed(Exception):
    """调用未确认落库，不是模型错误，不能执行或重新结算。"""


class _ToolDispatchTimeout(TimeoutError):
    """Runtime 等待写入调用时到达截止，不是模型流读取失败。"""


class _ToolResultWriteFailed(Exception):
    """确认正文已结算，但工具结果写入失败，不自动续轮。"""


@dataclass(frozen=True, slots=True)
class _ReplyResult:
    model_status: str
    continue_run: bool = False
    history_anchor: int | None = None
    text: str | None = None
    silent: bool = False
    voice_incomplete: bool = False
    next_voice_opening: VoiceOpening | None = None


@dataclass(frozen=True, slots=True)
class _RunResult:
    text: str | None = None
    silent: bool = False


@dataclass(slots=True)
class _QuickReply:
    pending: bool = False


@dataclass(frozen=True, slots=True)
class ActiveRun:
    run_id: str
    completed_tool_rounds: int = 0


class Runtime:
    """每个 Session 一个队列和一个活动运行；可共享模型、工具和 SQLite。"""

    def __init__(self, session_id: str, history: History, model: Model, channel: Channel | None, *,
                 tools: Tools | None = None, settings: RuntimeSettings | None = None,
                 thinking: bool = False, instructions: str | None = None, delivery_idle_timeout: float | None = None,
                 retry_sqlite_locks: bool = False, compactions: Compactions | None = None,
                 workspace: Workspace | None = None, agent: Agent | None = None, model_origin: bytes | None = None,
                 reply_to_parent: Callable[[AgentReply], bool] | None = None, quick_reply_mode: bool = False) -> None:
        if not session_id:
            raise ValueError("session_id must be non-empty")
        if agent is not None and agent.session_id != session_id:
            raise ValueError("agent session does not match runtime session")
        if (reply_to_parent is not None) != (agent is not None and agent.parent_agent_id is not None):
            raise ValueError("only a child agent requires a parent reply destination")
        if reply_to_parent is not None and channel is not None:
            raise ValueError("child agent cannot have a user channel")
        self.agent = agent
        self._reply_to_parent = reply_to_parent
        self.session_id = session_id
        self.history = history
        self._model = model
        self._channel = channel
        self._delivery_idle_timeout = delivery_idle_timeout
        self._workspace = workspace
        self._tools = tools if tools is not None else Tools()
        self._explicit_end = any(spec.name == END_RUN_TOOL_NAME for spec in self._tools.specs)
        if not isinstance(quick_reply_mode, bool):
            raise ValueError("quick_reply_mode 必须为布尔值 true 或 false")
        if quick_reply_mode and not self._explicit_end:
            raise ValueError("quick_reply_mode 启用时必须提供 end_run 工具")
        self._quick_reply_mode = quick_reply_mode
        # 一个 Session 的输入由此 Runtime 串行写入；只保留待确认入模的输入 ID 范围，不积攒逐条状态。
        self._unseen_human_span: tuple[int, int] | None = None
        self._settings = settings if settings is not None else RuntimeSettings()
        self._thinking = thinking
        self._instructions = instructions
        self._origin_options = {"model_origin": model_origin} if model_origin is not None else {}
        self._pending: deque[tuple[MessageDelivery, ...]] = deque()
        self._active_run: ActiveRun | None = None
        self._supersede_model: Callable[[], None] | None = None
        self._restart_from: int | None = None
        self._trigger: Callable[[], bool] | None = None
        self._trigger_retry_wake: asyncio.Event | None = None
        self._reply_commit_failed = False
        self._input_blocked: Literal["retryable", "unsafe"] | None = None
        self._input_retry_requested = False
        self._worker: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._retired_deliveries: set[asyncio.Task[Receipt]] = set()
        self._retired_models: set[asyncio.Task[bool]] = set()
        self._closed = False
        self._sqlite = SQLiteAccess(retry_locks=retry_sqlite_locks, stopped=lambda: self._closed)
        self._shutdown_sqlite = SQLiteAccess(retry_locks=retry_sqlite_locks, stopped=lambda: False)
        self._owns_compactions = compactions is None
        self._compactions = compactions if compactions is not None else Compactions(history)
        self._compactions.check_owner(history)
        self._context = Context(history, self._settings, self._compactions, model=model, sqlite=self._sqlite)
        self._idle = asyncio.Event()
        self._idle.set()
        self.last_failure: str | None = None

    def submit_messages(self, deliveries: Sequence[MessageDelivery]) -> None:
        """在同一个事件循环同步接收有序混合批次；不立即写入历史。"""
        if self._closed:
            raise RuntimeError("runtime is closed")
        batch = tuple(deliveries)
        validate_deliveries(batch)
        if self.agent is None and any(item.delegation is not None for item in batch):
            raise ValueError("delegated input requires an agent binding")
        if not batch:
            return
        loop = asyncio.get_running_loop()
        self._trigger = None  # 已经收到的消息优先于尚未运行的空转写唤醒。
        self._pending.append(batch)
        if self._supersede_model is not None and any(item.voice_transcript for item in batch):
            self._supersede_model()
        if self._trigger_retry_wake is not None:
            self._trigger_retry_wake.set()
        self._input_retry_requested = True
        if self._input_blocked == "retryable":
            self._input_blocked = None
        _LOG.debug("runtime input queued; messages=%d pending=%d", len(batch), len(self._pending))
        self._start_worker(loop)

    def trigger_run(self, can_start: Callable[[], bool] = lambda: True) -> None:
        """无输入地请求一次新运行；队列有内容或路由过期时让位。"""
        if (self._closed or self._reply_to_parent is not None or self._pending or self._input_blocked
                or self._reply_commit_failed):
            return
        self._trigger = can_start
        self._start_worker(asyncio.get_running_loop())

    def _has_work(self) -> bool:
        return bool(self._pending) or self._trigger is not None

    def _start_worker(self, loop: asyncio.AbstractEventLoop) -> None:
        if (self._worker is None and self._has_work() and not self._closed and not self._input_blocked
                and self._has_model_slot()):
            self._idle.clear()
            self._worker = loop.create_task(self._drain())

    def _has_model_slot(self) -> bool:
        pending = sum(not task.done() for task in self._retired_models)
        if pending < _MAX_RETIRED_MODELS:
            return True
        if self.last_failure != "model_cleanup_blocked":
            _LOG.warning("model cleanup capacity reached; pending=%d", pending)
            self.last_failure = "model_cleanup_blocked"
        return False

    async def _wait_for_model_slot(self) -> None:
        while not self._closed and not self._has_model_slot():
            # 保持同一工具链和已提交的调用结果；关闭仅取消等待者，不动旧收尾任务。
            pending = tuple(task for task in self._retired_models if not task.done())
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        if self.last_failure == "model_cleanup_blocked" and not self._closed:
            self.last_failure = None

    @property
    def idle(self) -> bool:
        return self._idle.is_set()

    @property
    def active_run(self) -> ActiveRun | None:
        return self._active_run

    @property
    def has_pending_messages(self) -> bool:
        return bool(self._pending)

    @property
    def input_retry_forbidden(self) -> bool:
        return self._input_blocked == "unsafe"

    async def wait_idle(self) -> None:
        """等待队列停转；输入故障或模型清理达到上限时也会返回，原因见 last_failure。"""
        await self._idle.wait()

    def stop_accepting(self) -> None:
        """同步关停入口；可以在调度异步清理之前调用。"""
        self._closed = True
        if self._owns_compactions:
            self._compactions.stop()

    async def close(self) -> None:
        if self._close_task is None:
            self.stop_accepting()
            worker = self._worker
            if worker is not None:
                worker.cancel()
            self._close_task = asyncio.create_task(self._finish_close(worker))
        closing = self._close_task
        interrupted = None
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError as exc:
                # 并发或反复取消关闭调用方，均不再次取消 worker 或提前交还会话。
                interrupted = exc
        closing.result()
        if interrupted is not None:
            raise interrupted

    async def _finish_close(self, worker: asyncio.Task[None] | None) -> None:
        if worker is not None:
            await asyncio.gather(worker, return_exceptions=True)
        if self._retired_models:
            _, pending = await asyncio.wait(tuple(self._retired_models), timeout=_MODEL_CLOSE_GRACE)
            if pending:
                _LOG.warning("model cleanup still running after shutdown grace; pending=%d", len(pending))
        if self._owns_compactions:
            await self._compactions.close()
        self._pending.clear()
        self._trigger = None
        self._worker = None
        self._idle.set()

    async def _drain(self) -> None:
        try:
            while self._has_work() and not self._closed and not self._input_blocked and self._has_model_slot():
                trigger, self._trigger = self._trigger, None
                try:
                    await self._process(uuid4().hex, trigger=trigger)
                finally:
                    self._active_run = None
        finally:
            self._worker = None
            self._idle.set()

    def _has_pending_transcript(self, *, skip: int = 0) -> bool:
        return any(item.voice_transcript for batch in islice(self._pending, skip, None) for item in batch)

    async def _record_pending(self, run_id: str, *, start: bool = False,
                              fresh_inputs: _FreshInputs,
                              allow_merge: bool = False) -> tuple[list[int], bool, bool]:
        def append() -> tuple[list[int], bool, int, bool, tuple[MessageDelivery, ...]]:
            # 每次安全尝试都判断转写是否已入队；没有转写时只写队首。
            merged = allow_merge and self._has_pending_transcript()
            batch_count = len(self._pending) if merged else 1
            batch = tuple(item for batch in self._pending for item in batch) if merged else self._pending[0]
            if self.agent is not None:
                ids, started = self.history.append_agent_inputs(self.agent.agent_id, run_id, batch, start=start)
            else:
                ids = self.history.append(self.session_id, (item.message for item in batch), retryable_io=True)
                started = start and bool(ids) and any(item.intent == "trigger" for item in batch)
            return ids, started, batch_count, merged, batch

        # 写入期间才到达的新输入可以再提供一次有界尝试；之前的入队不累积预算。
        self._input_retry_requested = False
        try:
            ids, started, batch_count, merged, batch = await self._sqlite.write_input(append)
        except Exception as exc:
            raise _InputWriteFailed from exc
        # 只移除本次事务已确认的批次。
        for _ in range(batch_count):
            self._pending.popleft()
        if self._quick_reply_mode and ids:
            def human(delivery: MessageDelivery) -> bool:
                return delivery.delegation is None and _is_human_message(delivery.message)

            if len(ids) == len(batch):
                human_ids = [message_id for message_id, item in zip(ids, batch, strict=True) if human(item)]
            else:
                # 只有委派条目可能被跳过；存储已改写已消费委派的来源，投影时再按真实来源筛选。
                human_ids = ids if any(map(human, batch)) else []
            if human_ids:
                prior = self._unseen_human_span
                self._unseen_human_span = (prior[0] if prior is not None else human_ids[0], human_ids[-1])
        # 委派条目可能未写入。无法一一对应时不授予依据，不把某条的来源借给其他消息。
        if len(ids) == len(batch):
            names = {spec.name for spec in self._tools.specs}
            needs_contact_refs = bool(SPEAKER_MUTATION_TOOLS & names)
            for message_id, item in zip(ids, batch, strict=True):
                source: FeishuContactInput | None = None
                if (item.intent == "trigger" and item.delegation is None
                        and item.message.source == UserSource("human")):
                    if item.feishu_private_text:
                        source = "private_text"
                    elif item.voice_transcript and item.message.text.strip():
                        source = "call_transcript"
                if needs_contact_refs and item.message.kind == "user":
                    fresh_inputs[message_id] = (source, None)
                elif SPEAKER_STATUS in names and item.voice_opening is not None:
                    fresh_inputs[message_id] = (None, item.voice_opening)
        _LOG.debug("runtime input recorded; run=%s messages=%d", run_id if started or not start else None, len(ids))
        return ids, started, merged

    async def _process(self, run_id: str, *, trigger: Callable[[], bool] | None) -> None:
        self.last_failure = None
        clock = asyncio.get_running_loop().time
        started = clock()
        recorded = False
        result = None
        fresh_inputs: _FreshInputs = {}
        quick_reply = _QuickReply() if self._quick_reply_mode else None
        try:
            if trigger is None:
                restart_from = self._restart_from
                message_ids, recorded, merged = await self._record_pending(
                    run_id, start=True, allow_merge=restart_from is not None, fresh_inputs=fresh_inputs)
                self._restart_from = None
                if recorded:
                    self._active_run = ActiveRun(run_id)
                    protected_from = restart_from if merged and restart_from is not None else message_ids[0]
                    result = await self._run(run_id, protected_from, fresh_inputs=fresh_inputs, quick_reply=quick_reply)
            else:
                self._restart_from = None

                def can_start() -> bool:
                    # 窗口查询的失效回调可能同步提交消息；复核队列。
                    return self._idle_for_trigger() and trigger() and self._idle_for_trigger()

                prepared = await self._prepare_trigger(run_id, can_start)
                if prepared is not None:
                    recorded = True
                    self._active_run = ActiveRun(run_id)
                    result = await self._run(run_id, prepared.protected_from, first_context=prepared,
                                              can_dispatch_first=can_start, fresh_inputs=fresh_inputs,
                                              quick_reply=quick_reply)
        except _InputWriteFailed as exc:
            self.last_failure = "input_write_failed"
            cause = exc.__cause__
            safe_to_retry = isinstance(cause, RetryableInputWrite) or (
                isinstance(cause, OperationalError) and is_sqlite_lock_error(cause))
            # 提交结果不确定或回滚失败不能重试；到达写入边界的新输入不会覆盖这条底线。
            self._input_blocked = "retryable" if safe_to_retry else "unsafe"
            if safe_to_retry and self._input_retry_requested:
                self._input_blocked = None
            if isinstance(cause, RetryableInputWrite):
                cause = cause.__cause__
            _LOG.error("runtime input write failed; queue=%s run=%s error_type=%s sqlite_code=%s",
                       self._input_blocked or "retry_requested", run_id, type(cause).__name__,
                       getattr(cause, "sqlite_errorcode", None))
        except asyncio.CancelledError:
            _LOG.debug("runtime run cancelled; run=%s", run_id)
            raise
        except (ModelError, TimeoutError) as exc:
            self.last_failure = "context_failed"
            _LOG.warning("runtime context failed (%s); run=%s",
                         "timeout" if isinstance(exc, TimeoutError) else exc.diagnostic, run_id)
        except Exception as exc:
            self.last_failure = "runtime_failed"
            _LOG.error("session runtime could not finish the current input; run=%s error_type=%s",
                       run_id, type(exc).__name__)
        if self.agent is not None and recorded and not self._closed:
            await self._finish_agent_run(run_id, result)
        _LOG.debug("runtime run finished; run=%s status=%s elapsed_ms=%.0f",
                   run_id, self.last_failure or "complete", (clock() - started) * 1000)

    async def _finish_agent_run(self, run_id: str, outcome: _RunResult | None) -> None:
        error = self.last_failure
        silent = error is None and outcome is not None and outcome.silent
        result = outcome.text if outcome is not None else None
        if self._reply_to_parent is not None and not silent and error is None and (not result or not result.strip()):
            error = self.last_failure = "empty_result"
        if error is not None:
            result = None
        try:
            if silent:
                await self._sqlite.write_input(lambda: self.history.finish_agent_run(run_id, silent=True))
            else:
                await self._sqlite.write_input(lambda: self.history.finish_agent_run(run_id, result=result, error=error))
        except Exception as exc:
            self.last_failure = "run_terminal_write_failed"
            _LOG.error("agent terminal write failed; run=%s error_type=%s", run_id, type(exc).__name__)
            return
        if silent or self._reply_to_parent is None or self._closed:
            return
        assert self.agent is not None
        notice = AgentReply(self.agent.agent_id, run_id, result=result, error=error)
        if self._reply_to_parent(notice):
            _LOG.debug("agent reply queued; agent=%s run=%s", self.agent.agent_id, run_id)

    def _idle_for_trigger(self) -> bool:
        return not (self._closed or self._pending or self._reply_commit_failed)

    async def _prepare_trigger(self, run_id: str, can_start: Callable[[], bool]) -> PreparedContext | None:
        if not can_start():
            return None
        prepared = await self._prepare_run(run_id, None, can_send=self._idle_for_trigger)
        if prepared is None:
            return None
        agent = self.agent

        def start() -> bool:
            if not self._idle_for_trigger():
                return False
            if agent is None:
                return can_start()
            # 拿到写锁后再检查；锁重试期间仍可能有收件落库或旧通话失效。
            return self.history.start_agent_run(agent.agent_id, run_id, can_start=can_start)

        return prepared if await self._sqlite(start) else None

    async def _prepare_run(self, run_id: str, protected_from: int | None, *,
                           can_send: Callable[[], bool], run_start: RunStart | None = None) -> PreparedContext | None:
        try:
            # 无消息首轮在确认提交运行前不启动额外的摘要请求。
            last_input_tokens = (await self._sqlite(self.history.last_input_tokens, self.session_id,
                                                   **self._origin_options) if protected_from is not None else None)
            return await self._context.prepare(self.session_id, thinking=self._thinking,
                                               tools=self._tools.specs,
                                               protected_from=protected_from, can_send=can_send,
                                               last_input_tokens=last_input_tokens, run_start=run_start)
        except OperationalError as exc:
            if not is_sqlite_lock_error(exc):
                raise
            self.last_failure = "context_lock_timeout"
            _LOG.warning("runtime context lock retries exhausted; run=%s sqlite_code=%s",
                         run_id, getattr(exc, "sqlite_errorcode", None))
            return None

    async def _run(self, run_id: str, protected_from: int, *,
                   fresh_inputs: _FreshInputs, quick_reply: _QuickReply | None,
                   first_context: PreparedContext | None = None,
                   can_dispatch_first: Callable[[], bool] | None = None) -> _RunResult | None:
        def can_send() -> bool:
            return not self._closed

        run_start = None
        voice_opening = None
        for index in range(self._settings.max_tool_rounds):
            if not can_send():
                return None
            prepared = first_context if index == 0 else None
            while prepared is None:
                pending_before_prepare = len(self._pending)
                # 续轮仍可使用本 Run 的原始证据和有效邀请；不可用的来源标签不阻止摘要。
                keep_from = min(
                    (message_id for message_id, (source, offer) in fresh_inputs.items()
                     if message_id < protected_from
                     and (source is not None or (offer is not None and offer.available()))),
                    default=protected_from,
                )
                prepared = await self._prepare_run(run_id, keep_from, can_send=can_send, run_start=run_start)
                if prepared is None:
                    return None
                if self._has_pending_transcript(skip=pending_before_prepare):
                    # 准备上下文可能等待读锁；先纳入期间到达的转写，再取新快照。
                    while self._pending:
                        await self._record_pending(run_id, fresh_inputs=fresh_inputs)
                    prepared = None
            run_start = prepared.run_start
            result = await self._reply(
                run_id, prepared, can_dispatch=can_dispatch_first if index == 0 else None,
                fresh_inputs=fresh_inputs, voice_opening=voice_opening, quick_reply=quick_reply)
            if result.model_status != "complete":
                if (result.model_status != "model_interrupted" or self._reply_to_parent is not None
                        or self._explicit_end):
                    self.last_failure = result.model_status
                return None
            if self._explicit_end and result.voice_incomplete:
                self.last_failure = "voice_delivery_incomplete"
                return None
            if not result.continue_run:
                return _RunResult(text=None if result.silent else result.text, silent=result.silent)
            # 保护新入库的正文或整批调用结果；没有可回放的新行时保留上一轮的保护线。
            if result.history_anchor is not None:
                protected_from = result.history_anchor
            # 声明只绑定紧邻的后继请求，不追挂本请求已输出的正文，也不跨 Run。
            voice_opening = result.next_voice_opening
            if index + 1 == self._settings.max_tool_rounds:
                self.last_failure = "tool_round_limit"
                return None
            if not can_send():
                return None
            await self._wait_for_model_slot()
            if not can_send():
                return None
            while self._pending:
                await self._record_pending(run_id, fresh_inputs=fresh_inputs)
        return None

    async def _reply(self, run_id: str, prepared: PreparedContext, *,
                     can_dispatch: Callable[[], bool] | None,
                     fresh_inputs: _FreshInputs, voice_opening: VoiceOpening | None,
                     quick_reply: _QuickReply | None) -> _ReplyResult:
        self._reply_commit_failed = False  # 新回复有自己的结算，不沿用上一条的失败。
        trigger_preempted = False
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()
        assert owner is not None
        info = ReplyInfo(uuid4().hex, self.session_id, run_id, loop.time())
        contact_refs: dict[str, FeishuContactInput] = {}
        declared_opening: VoiceOpening | None = None

        def declare_voice_opening() -> bool:
            nonlocal declared_opening
            if declared_opening is None:
                for block in reversed(prepared.blocks):
                    entry = fresh_inputs.get(block.end_id)
                    if entry is not None and (offer := entry[1]) is not None and offer.available():
                        declared_opening = offer
                        return True
            return False

        def project_input(message_id: int, message: Message) -> Message:
            entry = fresh_inputs.get(message_id)
            if entry is None or message.kind != "user":
                return message
            source, _ = entry
            if source is None:
                label = "本条不可作为声音设置操作的依据"
            else:
                ref = uuid4().hex[:12]
                contact_refs[ref] = source
                label = ("飞书私聊文字" if source == "private_text" else "实时通话转写") + f"；request_ref: {ref}"
            # 仅修改本次模型请求的投影，不改历史、不进入后台摘要。
            prefix = f"【Runtime 来源：{label}】\n"
            for index, part in enumerate(message.parts):
                if isinstance(part, Text):
                    return replace(message, parts=(*message.parts[:index], replace(part, text=prefix + part.text),
                                                   *message.parts[index + 1:]))
            return replace(message, parts=(Text(prefix), *message.parts))
        # 真实 Agent 以父子关系为准；独立构造的 Runtime 视作主 Session。
        retry_model = self.agent is None or self.agent.parent_agent_id is None
        diagnostics = ModelRequestDiagnostics("reply", self._settings.model_timeout, run_id, info.reply_id)
        tools = self._tools.specs
        text: list[str] = []
        output_parts: tuple[Part, ...] | None = None
        request_locks = self._tools.request_locks()
        accepted_calls: dict[str, ToolCall] = {}
        scheduled: dict[str, asyncio.Task[bool]] = {}
        # 等正文的调用已暂存但未派发；放行时按接收顺序创建任务，避免后来帧抢串行锁。
        deferred: list[ToolCall] = []
        # 仅通过授权及参数验证的控制调用等待请求终态；普通工具和正文仍实时处理。
        end_run_allowed: asyncio.Future[bool] = loop.create_future()
        settled_end_runs: set[str] = set()
        ownership = ExitStack()
        owns_reply = False

        def is_generated_prefix(prefix: str) -> bool:
            offset = 0
            for delta in text:
                part = delta[:len(prefix) - offset]
                if not prefix.startswith(part, offset):
                    return False
                offset += len(part)
                if offset == len(prefix):
                    return True
            return False

        idle_timeout = self._delivery_idle_timeout
        reply = ReplyStream(info, validate_progress=is_generated_prefix if self._channel is not None else None)
        channel = self._channel
        hold_blank_prefix = channel is not None and self._explicit_end
        selected: ReplyDelivery | None = None
        delivery_started: asyncio.Future[None] = loop.create_future()

        async def deliver(target: ReplyDelivery) -> Receipt:
            try:
                if not delivery_started.done():
                    delivery_started.set_result(None)
                return await target.deliver(reply)
            finally:
                reply.delivery_finished_at = loop.time()

        delivery: asyncio.Task[Receipt] | None = None
        has_user_channel = self._channel is not None
        model_complete = False
        full_copy_attempted = False
        model_task: asyncio.Task[bool] | None = None
        superseded: asyncio.Future[None] = loop.create_future()
        reply_closed = False
        voice_incomplete = False
        input_tokens: int | None = None
        accept_model_events = True
        reader_closing = False
        read_deadline: ModelDeadline | None = None
        round_deadline: ModelDeadline | None = None
        made_progress = False
        stop_stream = getattr(self._model, "stop_stream", None)

        def finish_reply_stream() -> None:
            nonlocal reply_closed
            if not reply_closed:
                reply_closed = True
                if delivery is not None:
                    reply.start_delivery_wait(idle_timeout, _DELIVERY_TIMEOUT)
                reply.close()

        def queue_full_copy() -> None:
            nonlocal full_copy_attempted
            if full_copy_attempted or selected is None or selected.on_model_complete is None:
                return
            generated = "".join(text)
            if not generated.strip():
                return
            # 后台副本只尝试一次；回执和历史仍独立结算。
            full_copy_attempted = True
            try:
                selected.on_model_complete(info, generated)
            except Exception:
                _LOG.warning("background reply could not be queued; reply=%s", info.reply_id)

        def voice_interrupted() -> bool:
            if not reply.voice_delivery or delivery is None or not delivery.done():
                return False
            receipt = self._read_receipt(reply, delivery)
            return (receipt is not None and receipt.status != DeliveryStatus.FULL
                    and is_generated_prefix(receipt.confirmed))

        def can_start_tool() -> bool:
            # 工具拿锁可能先于 Runtime 汇合点恢复；直接检查投递任务的同步终态。
            # 汇合后也尊重投递超时等不完整结算。
            return not (self._closed or superseded.done() or voice_incomplete or voice_interrupted())

        def reply_write_failed() -> None:
            # 回复或工具结果写入失败；只作废唤醒，不动真实输入。
            self._reply_commit_failed = True
            self._trigger = None

        def can_accept_model_events() -> bool:
            return accept_model_events and not (self._closed or superseded.done() or voice_interrupted())

        def can_start_delayed_tool() -> bool:
            if not can_start_tool():
                return False
            if model_complete:
                return True  # 已验证完整结束，工具仍可结算，不再受生成截止约束。
            if not accept_model_events or model_deadline_reached():
                return False
            # 读流任务可能先于 Runtime 汇合报告超时或取消。
            return (model_task is None or not model_task.done()
                    or (not model_task.cancelled() and not isinstance(model_task.exception(), TimeoutError)))

        async def run_tool(call: ToolCall, context: ToolContext, *, delayed: bool, rejection: str | None) -> bool:
            try:
                if rejection is not None:
                    result = rejection
                elif superseded.done() or (delayed and not can_start_delayed_tool()):
                    result = TOOL_CANCELLED  # 调用已记录，处理器尚未开始。
                else:
                    result = await self._tools.execute(
                        call, context, request_locks=request_locks,
                        can_start_serial=can_start_delayed_tool if delayed else can_start_tool)
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise  # 未返回结果的工具维持原有取消行为。
                result = TOOL_CANCELLED

            is_end_run = call.name == END_RUN_TOOL_NAME and result == END_RUN_ACCEPTED
            if is_end_run and not await end_run_allowed:
                result = '{"status":"ignored","reason":"model_incomplete"}'

            def persist_result() -> None:
                self.history.record_tool_result(self.session_id, info.reply_id, call.id, result)

            try:
                try:
                    await self._sqlite.write_input(persist_result)
                except asyncio.CancelledError:
                    if not self._closed or not self._tools.records_result_on_shutdown(call.name):
                        raise
                    # 只补写工具已返回的结果；取消可能发生在等待 SQLite 锁时，不能重跑工具。
                    await self._shutdown_sqlite.write_input(persist_result)
            except Exception as exc:
                reply_write_failed()
                _LOG.error("tool result write failed; reply=%s error_type=%s sqlite_code=%s",
                           info.reply_id, type(exc).__name__, getattr(exc, "sqlite_errorcode", None))
                return False
            if is_end_run and result == END_RUN_ACCEPTED:
                settled_end_runs.add(call.id)
            return True

        def schedule_tool(call: ToolCall, *, delayed: bool = False, rejection: str | None = None) -> None:
            context = ToolContext(self.session_id, run_id, call.id,
                                  agent_id=self.agent.agent_id if self.agent is not None else None,
                                  workspace=self._workspace, reply_id=info.reply_id,
                                  feishu_contact_refs=MappingProxyType(contact_refs),
                                  declare_voice_opening=declare_voice_opening if call.name == SPEAKER_STATUS else None)
            scheduled[call.id] = loop.create_task(run_tool(call, context, delayed=delayed, rejection=rejection))

        def flush_deferred(*, rejection: str | None = None) -> None:
            for call in deferred:
                schedule_tool(call, delayed=True, rejection=rejection)
            deferred.clear()

        def disarm_model_deadlines() -> None:
            for deadline in (read_deadline, round_deadline):
                if deadline is not None:
                    deadline.disarm()

        def model_deadline_reached() -> bool:
            return any(deadline is not None and deadline.expired() for deadline in (read_deadline, round_deadline))

        projected_humans_through: int | None = None

        def discard_unseen_humans_through(through: int) -> None:
            span = self._unseen_human_span
            if span is not None and through >= span[0]:
                self._unseen_human_span = (through + 1, span[1]) if through < span[1] else None

        def confirm_model_response() -> None:
            nonlocal projected_humans_through
            if projected_humans_through is not None:
                discard_unseen_humans_through(projected_humans_through)
                projected_humans_through = None

        async def read_attempt(request: list[Message], schedule_summary: Callable[[], None] | None,
                               renew_idle: Callable[[], None] | None = None) -> bool | ModelError:
            nonlocal delivery, input_tokens, output_parts, reader_closing, model_complete, made_progress
            nonlocal selected, idle_timeout, owns_reply
            reader = asyncio.current_task()
            assert reader is not None
            if model_deadline_reached():
                raise TimeoutError
            _LOG.debug("model request started; run=%s reply=%s messages=%d tools=%d thinking=%s",
                       run_id, info.reply_id, len(request), len(tools), self._thinking)
            try:
                stream = self._model.stream(request, tools, thinking=self._thinking, instructions=self._instructions)
            except ModelError as error:
                return error
            async with aclosing(stream) as events:
                if schedule_summary is not None:
                    schedule_summary()
                while True:
                    # 只标记模型读取错误；下面的投递、事件处理和持久化不进入重试。
                    try:
                        event = await anext(events)
                    except ModelError as error:
                        return error
                    except StopAsyncIteration:
                        if superseded.done():
                            return False
                        if model_deadline_reached():
                            raise TimeoutError
                        if can_accept_model_events() and not (owner.cancelling() or reader.cancelling()):
                            confirm_model_response()  # 正常的空响应也确认请求；取消后的 EOF 不算。
                            queue_full_copy()
                        model_complete = True
                        return True
                    # 即使打断信号与这一帧同时就绪，也不能发布它或启动新的工具。
                    # 适配器在收到取消后吐出的迟到帧也一律丢弃。
                    if not can_accept_model_events():
                        reader_closing = True
                        disarm_model_deadlines()
                        return False
                    if owner.cancelling() or reader.cancelling():
                        raise asyncio.CancelledError
                    if model_deadline_reached():
                        # 已在传输收尾的适配器仍可能吐出缓存的终态；超时后不启动工具。
                        raise TimeoutError
                    if ((isinstance(event, TextDelta) and event.text) or isinstance(event, ToolReady)):
                        confirm_model_response()
                        made_progress = True
                        if renew_idle is not None:
                            renew_idle()
                    if isinstance(event, ModelClosing):
                        reader_closing = True
                        if event.complete:
                            confirm_model_response()
                            disarm_model_deadlines()
                            model_complete = True
                            queue_full_copy()
                            if has_user_channel:
                                # 回执可先于连接关闭结算；完整投递仍等连接收尾。
                                finish_reply_stream()
                            return True
                    elif isinstance(event, TextDelta) and event.text:
                        if not text:
                            first_text_at = loop.time()
                            reply.first_text_at = first_text_at
                            _LOG.debug("model first text; reply=%s elapsed_ms=%.0f", info.reply_id,
                                       (first_text_at - info.started_at) * 1000)
                        text.append(event.text)
                        if channel is not None:
                            first_handoff = delivery is None
                            if first_handoff and hold_blank_prefix and not event.text.strip():
                                # 首段非空白正文抵达前不选路；直到收尾都只有空白时不补投。
                                # 收尾补投无法保留首段语音拒收与相邻工具派发的顺序。
                                continue
                            if delivery is None:
                                # 首段交接同步选路；随后挂断或重拨不能改变已选通道。
                                if isinstance(channel, SelectableChannel):
                                    selected = channel.select_delivery(reply)
                                else:
                                    selected = ReplyDelivery(channel.deliver, idle_timeout)
                                idle_timeout = selected.idle_timeout
                                delivery = loop.create_task(deliver(selected))
                            if not delivery.done():
                                reply.publish("".join(text) if first_handoff and hold_blank_prefix else event.text)
                            if first_handoff and reply.voice_delivery:
                                # 先让语音投递进入同一回执接口，以便拒收先于相邻工具帧。
                                await delivery_started
                        if (quick_reply is not None and quick_reply.pending and event.text.strip()
                                and can_accept_model_events() and not model_deadline_reached()):
                            quick_reply.pending = False
                            flush_deferred()
                    elif isinstance(event, InputUsage):
                        confirm_model_response()
                        input_tokens = event.input_tokens
                    elif isinstance(event, AssistantPartsReady):
                        if output_parts is not None:
                            raise ModelError("invalid_sse_event")
                        output_parts = event.parts
                        if output_parts:
                            confirm_model_response()
                    elif isinstance(event, ToolReady):
                        call = event.call
                        if call.id in accepted_calls:
                            raise ModelError("duplicate_tool_id")
                        staged = Message("assistant", _settled_parts(
                            "", (*accepted_calls.values(), call), {}, output_parts))

                        def persist_call() -> bool:
                            nonlocal owns_reply
                            # SQLite 锁重试会让出事件循环。每次真正写入前都重新核对路由。
                            if not can_accept_model_events() or model_deadline_reached():
                                return False
                            if not owns_reply:
                                ownership.enter_context(self.history.own_reply(info.reply_id))
                                owns_reply = True
                            self.history.stage_tool_calls(self.session_id, info.reply_id, staged)
                            return True

                        try:
                            persisted = await self._sqlite.write_input(persist_call)
                        except asyncio.CancelledError:
                            # 到点不代表取消来自截止；外部取消不能按本地中断保留私有元数据。
                            if not owner.cancelling() and any(deadline is not None and deadline.owns_cancellation()
                                                             for deadline in (read_deadline, round_deadline)):
                                raise _ToolDispatchTimeout from None
                            raise
                        except Exception:
                            reply_write_failed()
                            raise _ToolCallWriteFailed from None
                        wait_for_text = quick_reply is not None and quick_reply.pending
                        if persisted:
                            accepted_calls[call.id] = call
                            if wait_for_text:
                                deferred.append(call)
                        if not can_accept_model_events():
                            reader_closing = True
                            disarm_model_deadlines()
                            return False
                        if not persisted or model_deadline_reached():
                            raise _ToolDispatchTimeout
                        if not wait_for_text:
                            schedule_tool(call)

        async def read_model() -> bool:
            nonlocal diagnostics, input_tokens, output_parts, read_deadline, round_deadline
            nonlocal reader_closing, trigger_preempted
            reader = asyncio.current_task()
            assert reader is not None
            summary_deadline: ModelDeadline | None = None

            def can_start_attempt() -> bool:
                nonlocal trigger_preempted
                if reader.cancelling() or owner.cancelling():
                    raise asyncio.CancelledError
                if not can_accept_model_events():
                    return False
                if can_dispatch is not None:
                    trigger_preempted = not can_dispatch()
                    if reader.cancelling() or owner.cancelling():
                        raise asyncio.CancelledError
                    if trigger_preempted:
                        return False
                return True

            def can_send_summary() -> bool:
                if (not can_accept_model_events()
                        or (summary_deadline is not None and summary_deadline.expired())
                        or (round_deadline is not None and round_deadline.expired())
                        or reader.cancelled() or reader.cancelling() or owner.cancelling()):
                    return False
                if reader.done():
                    return reader.exception() is None and reader.result()
                return True

            def prepare_summary() -> None:
                if not can_send_summary():
                    return
                try:
                    summary = self._context.summary_request(self.session_id, prepared, assembled)
                except Exception:
                    _LOG.warning("model summary preparation failed; preserving original context")
                    return
                if summary is not None and can_send_summary():
                    prefix, prompt = summary
                    self._compactions.start(self.session_id, prefix, prompt, tools, model=self._model,
                                            thinking=self._thinking, timeout=self._settings.model_timeout,
                                            run_id=run_id, instructions=self._instructions,
                                            can_send=can_send_summary)

            def schedule_summary() -> None:
                nonlocal summary_deadline
                # 单轮只排一次，不阻塞首个请求；后台摘要仍用自己的固定时限。
                if prepared.compactable_groups:
                    summary_deadline = read_deadline
                    loop.call_soon(prepare_summary)

            def arm_quick_reply() -> None:
                nonlocal projected_humans_through
                if quick_reply is None or self._unseen_human_span is None:
                    return
                # 摘要覆盖是裁剪，不是这些原始消息获得了模型响应。
                if assembled.summary is not None:
                    discard_unseen_humans_through(assembled.summary.covers_through)
                span = self._unseen_human_span
                if span is None:
                    return
                first, last = span
                for block in reversed(assembled.blocks):
                    if block.end_id < first:
                        break
                    if block.end_id <= last and any(map(_is_human_message, block.messages)):
                        # 首读前开启本 Run 门禁；失败重试复用它，确认模型响应后才消费有效输入。
                        quick_reply.pending = True
                        projected_humans_through = block.end_id
                        break

            async with model_deadline_at(loop.time() + self._settings.model_timeout, stop_stream) as read_deadline:
                assembled = await prepared.assemble(self._workspace)
                request = assembled.messages(project=project_input if fresh_inputs else None)
                if read_deadline.expired():
                    raise TimeoutError
                if not can_start_attempt():
                    return False
                if read_deadline.expired():
                    raise TimeoutError
                arm_quick_reply()
                if not retry_model:
                    result = await read_attempt(request, schedule_summary)
                    if isinstance(result, ModelError):
                        raise result
                    return result
            read_deadline = None

            # 主 Agent 的预算从第一次发模型请求开始，本地准备不计入。
            total_at = loop.time() + _MODEL_RETRY_BUDGET

            def next_idle_at() -> float | None:
                at = loop.time() + self._settings.model_idle_timeout
                # 更早的总截止已足够，不重复取消同一读取任务。
                return at if at < total_at else None

            attempt, delay = 1, _MODEL_RETRY_INITIAL_DELAY
            retrying = False
            outcome = "cancelled"
            try:
                async with model_deadline_at(total_at, stop_stream) as round_deadline:
                    while True:
                        if round_deadline.expired():
                            raise TimeoutError
                        diagnostics = ModelRequestDiagnostics(
                            "reply", self._settings.model_idle_timeout, run_id, info.reply_id)
                        try:
                            async with model_deadline_at(next_idle_at(), stop_stream) as attempt_deadline:
                                read_deadline = attempt_deadline
                                with diagnostics.activate():
                                    result = await read_attempt(
                                        request, schedule_summary if attempt == 1 else None,
                                        lambda: attempt_deadline.reschedule(next_idle_at()))
                        except TimeoutError:
                            if (made_progress or round_deadline.expired() or not attempt_deadline.expired()
                                    or diagnostics.close_failure is not None):
                                raise
                            reason = "model_idle_timeout"
                        else:
                            if isinstance(result, bool):
                                outcome = "complete" if result else "interrupted"
                                return result
                            if round_deadline.expired():
                                raise TimeoutError
                            # 原生适配器在首次读取里序列化请求；未进入传输的本地错误不重试。
                            if (made_progress or model_complete or diagnostics.stage == "request_build"
                                    or diagnostics.close_failure is not None):
                                raise result
                            reason = result.diagnostic

                        # 走到这里时旧流已退出；尚未发布的元数据不能带入下一次。
                        input_tokens = output_parts = None
                        read_deadline = None
                        reader_closing = False
                        if not can_start_attempt():
                            outcome = "interrupted"
                            return False
                        remaining = total_at - loop.time()
                        if remaining <= 0:
                            raise TimeoutError
                        wait = min(delay, remaining)
                        _LOG.debug("model retry scheduled; run=%s reply=%s attempt=%d reason=%s delay_s=%g",
                                   run_id, info.reply_id, attempt, reason, wait)
                        retrying = True
                        if can_dispatch is None:
                            await sleep(wait)
                        else:
                            # 只有空唤醒的退避让位，已开始的普通回复与实际读流不受影响。
                            wake = self._trigger_retry_wake = asyncio.Event()
                            try:
                                async with asyncio.timeout(wait):
                                    await wake.wait()
                            except TimeoutError:
                                pass
                            finally:
                                self._trigger_retry_wake = None
                        if round_deadline.expired():
                            raise TimeoutError
                        if not can_start_attempt():
                            outcome = "interrupted"
                            return False
                        delay = min(delay * 2, _MODEL_RETRY_MAX_DELAY)
                        attempt += 1
            except TimeoutError:
                outcome = "timeout"
                raise
            except Exception:
                outcome = "failed"
                raise
            finally:
                if retrying:
                    _LOG.debug("model retry finished; run=%s reply=%s attempts=%d result=%s",
                               run_id, info.reply_id, attempt, "complete" if model_complete else outcome)

        interrupted_locally = False

        def supersede_model() -> None:
            if (not model_complete and not superseded.done()
                    and model_task is not None and not model_task.done()):
                superseded.set_result(None)

        def retire_reader(task: asyncio.Task[bool]) -> None:
            nonlocal accept_model_events
            accept_model_events = False
            disarm_model_deadlines()
            self._retired_models.add(task)
            task.add_done_callback(self._model_cleanup_finished)
            if not reader_closing or not has_user_channel:
                if (stop_stream is None or not stop_stream(task)) and not task.cancelling():
                    task.cancel()

        async def complete_model() -> str:
            nonlocal model_task, interrupted_locally
            with diagnostics.activate():
                model_task = loop.create_task(read_model())
            while not model_task.done():
                if superseded.done() or voice_interrupted():
                    interrupted_locally = True
                    retire_reader(model_task)
                    return "complete" if model_complete else "model_interrupted"
                signal = delivery if delivery is not None else delivery_started
                # wait 不会把 Runtime worker 的取消直接传给原生读流；由 retire_reader 启动关闭预算。
                waiting = ((model_task, superseded, signal) if has_user_channel and not signal.done()
                           else (model_task, superseded))
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if model_complete or superseded.done():
                self._report_model_cleanup(model_task, diagnostics=diagnostics)
                interrupted_locally = superseded.done()
                return "complete" if model_complete else "model_interrupted"
            if model_task.cancelled():
                # 只观察子任务的取消；真正的外层取消由 asyncio.wait 继续抛出。
                return "model_cancelled"
            if model_task.result():
                return "complete"
            interrupted_locally = True
            return "model_interrupted"

        model_status = "complete"
        model_error = None
        try:
            try:
                self._supersede_model = supersede_model
                model_status = await complete_model()
                if trigger_preempted:
                    return _ReplyResult("model_interrupted")  # 尚未派发，无回复可结算。
                if model_status == "model_interrupted":
                    reply.abandon()
            except _ToolCallWriteFailed:
                raise
            except TimeoutError as exc:
                model_status = "model_timeout"
                interrupted_locally = isinstance(exc, _ToolDispatchTimeout)
                diagnostics.failed(exc)
                _LOG.warning("model request timed out; reply=%s", info.reply_id)
            except ModelError as exc:
                model_status = "model_failed"
                model_error = exc.diagnostic
                diagnostics.failed(exc)
                _LOG.warning("model response failed (%s); reply=%s", model_error, info.reply_id)
            except Exception as exc:
                model_status = "model_failed"
                diagnostics.failed(exc)
                _LOG.error("model adapter failed")
            finally:
                self._supersede_model = None
                if selected is not None and selected.require_complete_model and model_status != "complete":
                    reply.abandon()
                finish_reply_stream()

            generated = "".join(text)
            _LOG.debug("model request finished; reply=%s status=%s input_tokens=%s output_chars=%d tools=%d elapsed_ms=%.0f",
                       info.reply_id, model_status, input_tokens, len(generated), len(scheduled) + len(deferred),
                       (loop.time() - info.started_at) * 1000)
            # 工具结果各自写入；汇合后提交确认正文和投递结算。
            receipt = await self._delivery_result(reply, delivery, generated, idle_timeout=idle_timeout)
            if selected is not None and selected.require_complete_model and model_status != "complete":
                # 不把收齐了一段不完整模型输出记成用户已收到的正文。
                receipt = None
            played_opening = (voice_opening if model_status == "complete" and reply.voice_delivery
                              and receipt is not None and receipt.status == DeliveryStatus.FULL
                              and receipt.confirmed.strip() else None)
            if played_opening is not None and not (scheduled or deferred):
                played_opening.confirm()
            voice_incomplete = (reply.voice_delivery and receipt is not None
                                and receipt.status != DeliveryStatus.FULL)
            if model_status == "model_cancelled" and voice_interrupted():
                interrupted_locally = True
                model_status = "model_interrupted"
            if model_status == "model_interrupted" and (superseded.done() or voice_incomplete):
                # 两种语音打断都保留原运行中尚未被压缩的输入边界。
                covered = prepared.summary.covers_through if prepared.summary else 0
                self._restart_from = max(covered + 1, min(prepared.run_start.message_id, prepared.protected_from))
            round_complete = model_status == "complete" and not voice_incomplete
            end_run_allowed.set_result(round_complete)
            flush_deferred(rejection=_REPLY_REQUIRED if round_complete else TOOL_CANCELLED)

            # 内部会话不经过用户投递，只保留完整模型正文。
            generated_text = generated if not has_user_channel and model_status == "complete" else ""
            confirmed_text = receipt.confirmed if receipt else ""
            if scheduled:
                await asyncio.wait(scheduled.values())
            try:
                # 只有正常汇合看见工具任务取消时，才沿用原有的取消文本。
                results = {call_id: TOOL_CANCELLED for call_id, task in scheduled.items() if task.cancelled()}
                written = [task.result() for task in scheduled.values() if not task.cancelled()]
            except Exception:
                reply_write_failed()
                raise
            visible = confirmed_text if receipt else generated_text
            calls = tuple(accepted_calls.values())
            # Runtime 本地中断不否定已验证的顺序；从适配器读流失败时仍不能使用私有回放。
            if model_status == "complete" or (interrupted_locally and output_parts is not None):
                parts = _settled_parts(visible, calls, results, output_parts)
            else:
                # 已知响应未完整结束时，不把暂存的私有数据当作有效回放。
                parts = _settled_parts(visible, tuple(replace(call, private=None) for call in calls), results, None)
            # 保留原来的投递结算，即使已确认正文为空；未送达正文绝不进入历史。
            keep_reply = bool(parts) or (receipt is not None and receipt.status != DeliveryStatus.ZERO)
            rows = [Message("assistant", parts)] if keep_reply else []
            outcome = ReplyOutcome(info.reply_id, info.session_id, run_id, model_status,
                                   receipt.status if receipt else None, model_error=model_error,
                                   input_tokens=input_tokens if model_status == "complete" else None)
            try:
                ids = await self._sqlite.write_input(
                    lambda: self.history.finalize_reply(outcome, rows, **self._origin_options))
            except Exception:
                reply_write_failed()
                raise
            # 只有成功结算的结束调用不妨碍开场确认；同批失败或其他工具仍阻止确认。
            if played_opening is not None and settled_end_runs and scheduled.keys() == settled_end_runs:
                played_opening.confirm()
            _LOG.debug("reply committed; reply=%s receipt=%s confirmed_chars=%d tool_results=%d elapsed_ms=%.0f",
                       info.reply_id, receipt.status if receipt else None, len(confirmed_text), sum(written) + len(results),
                       (loop.time() - info.started_at) * 1000)
            # 普通文字和未提前发送全文的副本，在历史事务成功后才入队。
            try:
                if (not full_copy_attempted and confirmed_text and receipt is not None
                        and selected is not None and selected.after_commit is not None
                        and (not selected.require_complete_model or receipt.status == DeliveryStatus.FULL)):
                    selected.after_commit(info, confirmed_text)
            except Exception:
                _LOG.warning("background reply could not be queued; reply=%s", info.reply_id)
            if not all(written):
                raise _ToolResultWriteFailed
            if model_status == "complete" and scheduled and (active := self._active_run) is not None:
                self._active_run = replace(active, completed_tool_rounds=active.completed_tool_rounds + 1)
            ended = bool(settled_end_runs)
            continue_run = round_complete and not ended and (self._explicit_end or bool(scheduled))
            return _ReplyResult(model_status, continue_run=continue_run, history_anchor=ids[0] if parts else None,
                                text=generated_text or confirmed_text or None,
                                silent=ended and not generated.strip(), voice_incomplete=voice_incomplete,
                                next_voice_opening=declared_opening)
        finally:
            # 异常退出时先撤销工具（含还在等锁的调用），再等待可能延迟的模型收尾。
            for task in scheduled.values():
                if not task.done():
                    task.cancel()
            delivery_started.cancel()
            wait_for_child_model = False
            try:
                if accept_model_events and model_task is not None:
                    if not model_task.done():
                        retire_reader(model_task)
                        wait_for_child_model = not has_user_channel
                    elif not model_task.cancelled():
                        model_task.exception()
                if delivery is not None:
                    if not delivery.done():
                        self._abandon_delivery(reply, delivery)
                    elif not delivery.cancelled():
                        delivery.exception()
                if wait_for_child_model:
                    # 子任务仍持有串行执行权，原生传输收尾或耗尽预算后才能退出。
                    await asyncio.wait((model_task,))
            finally:
                try:
                    if scheduled:
                        await asyncio.gather(*scheduled.values(), return_exceptions=True)
                finally:
                    ownership.close()

    def _model_cleanup_finished(self, task: asyncio.Task[bool]) -> None:
        self._retired_models.discard(task)
        self._report_model_cleanup(task)
        if self.last_failure == "model_cleanup_blocked":
            # 只在碰到清理上限后恢复保留的队首；正常路径不等待退役任务。
            self._start_worker(task.get_loop())

    @staticmethod
    def _report_model_cleanup(task: asyncio.Task[bool], *,
                              diagnostics: ModelRequestDiagnostics | None = None) -> None:
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                if diagnostics is not None and isinstance(error, Exception):
                    diagnostics.failed(error)
                detail = error.diagnostic if isinstance(error, ModelError) else failure_category(error)
                _LOG.warning("model cleanup failed (%s)", detail)

    def _abandon_delivery(self, reply: ReplyStream, task: asyncio.Task[Receipt]) -> None:
        reply.abandon()
        if task not in self._retired_deliveries:
            self._retired_deliveries.add(task)
            task.add_done_callback(self._delivery_cleanup_finished)
            task.cancel()

    def _delivery_cleanup_finished(self, task: asyncio.Task[Receipt]) -> None:
        self._retired_deliveries.discard(task)
        if not task.cancelled():
            task.exception()  # 消化迟到异常；不改变已结算回复。

    async def _wait_delivery(self, reply: ReplyStream, delivery: asyncio.Task[Receipt]) -> str | None:
        """返回超时时的确认前缀；正常结束返回 None。"""
        clock = asyncio.get_running_loop().time
        while True:
            now, deadline, confirmed, playback_terminal = reply.delivery_snapshot()
            if playback_terminal is not None and playback_terminal < deadline:
                # 播放已终止且早于空闲截止，回执只待当前投递协程恢复，无需等待网络清理。
                if not delivery.done():
                    await asyncio.wait((delivery,))
                return None
            finished = reply.delivery_finished_at
            if delivery.done() and (now if finished is None else finished) < deadline:
                return None
            if now >= deadline:
                return confirmed
            # 设备只会延后截止；按旧截止唤醒时，重新同步取证即可。
            await asyncio.wait((delivery,), timeout=max(0, deadline - clock()))

    async def _delivery_result(self, reply: ReplyStream, delivery: asyncio.Task[Receipt] | None,
                               generated: str, *, idle_timeout: float | None) -> Receipt | None:
        if delivery is None:
            return None
        info = reply.info
        failed = Receipt(info.reply_id, DeliveryStatus.UNKNOWN)
        timeout_prefix = await self._wait_delivery(reply, delivery)
        if timeout_prefix is not None:
            self._abandon_delivery(reply, delivery)
            if idle_timeout is not None:
                _LOG.warning("reply delivery idle deadline reached; reply=%s", info.reply_id)
            return Receipt(info.reply_id, DeliveryStatus.UNKNOWN, timeout_prefix if generated.startswith(timeout_prefix) else "")
        receipt = self._read_receipt(reply, delivery)
        if (receipt is None or not generated.startswith(receipt.confirmed)
                or (receipt.status == DeliveryStatus.FULL and generated != receipt.confirmed)):
            return failed
        return receipt

    @staticmethod
    def _read_receipt(reply: ReplyStream, delivery: asyncio.Task[Receipt]) -> Receipt | None:
        if delivery.cancelled() or delivery.exception() is not None:
            return None
        receipt = delivery.result()
        if (not isinstance(receipt, Receipt) or receipt.reply_id != reply.info.reply_id
                or not isinstance(receipt.status, DeliveryStatus) or not isinstance(receipt.confirmed, str)
                or (receipt.status == DeliveryStatus.ZERO and receipt.confirmed)
                or (receipt.status == DeliveryStatus.PARTIAL and not receipt.confirmed)):
            return None
        return receipt
