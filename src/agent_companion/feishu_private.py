"""飞书按已核验用户注册 Runtime，文字和来电共用主 Session。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import datetime
import logging
from pathlib import Path
from sqlite3 import DatabaseError, OperationalError
from time import time
from typing import TYPE_CHECKING

from .channels.feishu.channel import FeishuChannel, FeishuInput, FeishuPoller, private_session_id
from .channels.feishu.cli import FeishuDiscovery, parse_open_id
from .protocol import ChannelUser, Message, MessageDelivery, ReplyDelivery, ReplyStream, VoiceOpening
from .runtime.calendar_timers import CalendarTimers
from .runtime.engine import Runtime
from .runtime.sqlite_access import SQLiteAccess
from .runtime.subtasks import AgentTree
from .session_scheduler import SessionScheduler, SessionSchedulers
from .speech.asr import FileASR
from .storage.sqlite import Agent, FeishuBindingError, FeishuRawConfirmationUnresolved, History, is_sqlite_lock_error

if TYPE_CHECKING:
    from .feishu_calls import IncomingCalls
    from .speech.speaker import SpeakerProfiles
    from .speech.voice import VoiceChannel
    from .storage._calendar_timers import CalendarTimerRow


_LOG = logging.getLogger(__name__)
_OpenAgent = Callable[[Agent, FeishuChannel, ChannelUser], AbstractAsyncContextManager[tuple[Runtime, AgentTree]]]


class _Route:
    def __init__(self, discovery: FeishuDiscovery, user: ChannelUser, *, history: History, open_agent: _OpenAgent,
                 schedulers: SessionSchedulers, inputs: FeishuInput, on_text_input: Callable[[], None],
                 speakers: SpeakerProfiles | None = None) -> None:
        self._history = history
        self._speakers = speakers
        self._inputs = inputs
        self._on_text_input = on_text_input
        self._user = user
        self._session_id = private_session_id(user)
        self._schedulers = schedulers
        self._scheduler: SessionScheduler | None = None
        self._revoke_input: Callable[[], None] | None = None
        self._stack = AsyncExitStack()
        self._agent: tuple[Runtime, AgentTree] | None = None
        self._agent_lock = asyncio.Lock()
        self._closed = False
        self._inbound_paused = False
        self._stop_call: Callable[[], None] | None = None
        self._select_call: Callable[[ReplyStream], ReplyDelivery | None] | None = None
        self._can_wake_call: Callable[[], bool] | None = None
        self._open_agent = open_agent
        self._inbound = asyncio.Event()
        self.channel = FeishuChannel(discovery.for_user(user), select_voice=self._select_voice)
        self._stack.push_async_callback(self.channel.close)

    def _inbound_stopped(self) -> bool:
        # 不确认再也无法从该 Runtime 队列消费的原始批次。
        return (self._closed or self._inbound_paused
                or (self._agent is not None and self._agent[0].input_retry_forbidden))

    def notify_inbound(self) -> None:
        if not self._inbound_stopped():
            self._inbound.set()

    async def prepare_agent(self, *, wait_for_lock: bool = True, retry_storage: bool = False) -> bool:
        if not wait_for_lock and self._agent_lock.locked():
            return False
        async with self._agent_lock:
            if self._closed:
                return False
            if self._agent is None:
                # 文字批次和来电共用同一存储身份和初始化锁。
                if retry_storage:
                    # 定时器没有飞书输入轮询自带的重试机会。
                    sqlite = SQLiteAccess(retry_locks=True, stopped=lambda: self._closed)
                    root = await sqlite.write_input(lambda: self._history.ensure_main_agent(self._session_id))
                    if self._closed:
                        return False
                else:
                    root = self._history.ensure_main_agent(self._session_id)
                self._agent = await self._stack.enter_async_context(
                    self._open_agent(root, self.channel, self._user))
                if self._closed:
                    self._agent[1].stop_accepting()
                else:
                    self._scheduler = self._schedulers.get_or_create(self._session_id)
                    self._revoke_input = self._scheduler.input_revoker()
            return not self._closed

    def submit_timer(self, delivery: MessageDelivery) -> bool:
        return (not self._closed and self._agent is not None and not self._agent[0].input_retry_forbidden
                and self._scheduler is not None
                and self._scheduler.submit_internal(delivery))

    def _submit_messages(self, deliveries: tuple[MessageDelivery, ...]) -> None:
        scheduler = self._scheduler
        if scheduler is None:
            raise RuntimeError("Feishu session scheduler is not bound")
        scheduler.session_input(deliveries)

    def watch_call(self, stop: Callable[[], None]) -> bool:
        if self._closed or self._stop_call is not None:
            return False
        self._stop_call = stop
        return True

    def call_started(self, stop: Callable[[], None], voice: VoiceChannel, *, check_window: Callable[[], bool],
                     idle_timeout: float, copy_text: bool, started_at: datetime) -> bool:
        scheduler = self._scheduler
        if (self._closed or self._stop_call != stop or self._select_call is not None
                or scheduler is None or voice.failed):
            return False

        enqueue_copy = self.channel.enqueue if copy_text else None
        target = ReplyDelivery(voice.deliver, idle_timeout=idle_timeout,
                               after_commit=enqueue_copy, on_model_complete=enqueue_copy)

        def select(reply: ReplyStream) -> ReplyDelivery | None:
            if voice.failed or not check_window():
                return None
            return scheduler.select_voice(reply, target)

        def can_wake() -> bool:
            return voice.can_wake and check_window() and voice.can_wake and self._inbox_empty()

        def current() -> bool:
            return self._stop_call == stop and self._select_call is select and not voice.failed

        def still_bound() -> bool:
            # 桌面检查可同步解绑和关停 VoiceChannel，检查后需要再次确认。
            return current() and check_window() and current()

        scheduler.call_started(stop)
        self._select_call = select
        self._can_wake_call = can_wake
        deliveries = []
        if self._speakers is not None:
            def matching_active() -> None:
                scheduler.submit_internal(MessageDelivery(Message("state_event", "声音匹配已生效。"), "record"))

            try:
                speaker = self._speakers.call(self._user, matching_active, still_bound=still_bound)
            except (DatabaseError, FeishuBindingError) as exc:
                # 不因可选功能读不到授权而拒接；不暂存音频、不猜测授权。
                _LOG.warning("speaker state unavailable; using ordinary VAD (error_type=%s)", type(exc).__name__)
            else:
                voice.bind_speaker(speaker)
                profile = speaker.profile
                if profile.authorization is None and not profile.prompted:
                    def available() -> bool:
                        # 桌面查询可重入解绑；通话和授权都以检查后的值为准。
                        return still_bound() and profile.authorization is None and not profile.prompted

                    def confirm() -> None:
                        if available():
                            profile.prompted = True

                    event = Message("state_event", "本通话可征求首次声音匹配采集授权；当前授权未决定。")
                    deliveries.append(MessageDelivery(event, "record", voice_opening=VoiceOpening(available, confirm)))
        event = Message("state_event", f"通话已接通 - {started_at.isoformat(sep=' ', timespec='seconds')}")
        connected = MessageDelivery(event, "trigger")
        self._submit_messages((*deliveries, connected))
        return True

    def call_input(self, stop: Callable[[], None], text: str | None, input_active: bool | None) -> None:
        scheduler = self._scheduler
        if self._closed or self._stop_call != stop or scheduler is None:
            return
        has_transcript = bool(text and text.strip())
        deliveries = ((MessageDelivery(Message("user", text), "trigger", voice_transcript=has_transcript),)
                      if text else ())
        can_wake = self._can_wake_call
        empty = text == "" and input_active is False and can_wake is not None and self._inbox_empty()
        if scheduler.call_input(stop, deliveries, input_active=input_active, empty_transcript=empty,
                                can_wake=can_wake if empty else None) and text:
            if has_transcript:
                self._on_text_input()
            self.channel.enqueue_transcript(text)

    def _inbox_empty(self) -> bool:
        scheduler = self._scheduler
        if (scheduler is None or self._agent is None or scheduler.has_pending_messages
                or self._agent[0].has_pending_messages):
            return False
        try:
            return not self._history.has_pending_feishu_input(self._user.key)
        except DatabaseError as exc:
            _LOG.warning("Feishu call wake skipped: inbox lookup failed (%s)", type(exc).__name__)
            return False

    def call_ended(self, stop: Callable[[], None], *, ended_at: datetime | None = None) -> None:
        if self._stop_call == stop:
            self._stop_call = self._select_call = self._can_wake_call = None
        if self._scheduler is not None:
            deliveries = ()
            if ended_at is not None:
                event = Message("state_event", f"通话已结束 - {ended_at.isoformat(sep=' ', timespec='seconds')}")
                deliveries = (MessageDelivery(event, "record"),)
            self._scheduler.call_ended(stop, deliveries)

    def _select_voice(self, reply: ReplyStream) -> ReplyDelivery | None:
        select = self._select_call
        return select(reply) if select is not None else None

    def stop_accepting(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.channel.stop_accepting()
        if self._revoke_input is not None:
            self._revoke_input()
            self._revoke_input = None
        self._scheduler = None
        if self._stop_call is not None:
            self._stop_call()
        if self._agent is not None:
            _, tree = self._agent
            tree.stop_accepting()

    async def run(self) -> None:
        try:
            async with self._stack:
                try:
                    while True:
                        await self._inbound.wait()
                        self._inbound.clear()
                        try:
                            while not self._inbound_stopped() and await self._inputs.process_next(
                                    self._user, self.channel, prepare=self.prepare_agent, submit=self._submit_messages,
                                    stopped=self._inbound_stopped, on_text_input=self._on_text_input):
                                await asyncio.sleep(0)
                        except FeishuRawConfirmationUnresolved:
                            self._inbound_paused = True
                            _LOG.warning("Feishu raw batch confirmation not verified; pausing this user's input"
                                         " until restart")
                        except OperationalError as exc:
                            if not is_sqlite_lock_error(exc):
                                raise
                            _LOG.warning("Feishu user session storage busy; retrying pending input on next poll")
                finally:
                    self.stop_accepting()
                    # 关停会取消来电任务；先等共享锁释放再退出栈。
                    async with self._agent_lock:
                        pass
        except OperationalError as exc:
            if not is_sqlite_lock_error(exc):
                raise
            _LOG.warning("Feishu user session cleanup storage busy; deferred agent recovery")


async def run_private_chats(discovery: FeishuDiscovery, history: History, asr: FileASR, *, account: ChannelUser,
                            started_ms: int, open_agent: _OpenAgent, schedulers: SessionSchedulers, workspace_root: Path,
                            incoming: IncomingCalls | None = None, speakers: SpeakerProfiles | None = None,
                            calendar_timers: CalendarTimers | None = None) -> None:
    inputs = FeishuInput(discovery, asr, history, workspace_root=workspace_root)
    routes: dict[ChannelUser, _Route] = {}
    tasks: list[asyncio.Task[None]] = []
    stopping = False

    async with asyncio.TaskGroup() as group:
        def route_for(user: ChannelUser) -> _Route:
            # 不让出事件循环：文字与来电同时到达时也只生成一条用户路由。
            if user == account or stopping:
                raise ValueError("invalid Feishu peer registration")
            route = routes.get(user)
            if route is None:
                route = _Route(discovery, user, history=history, open_agent=open_agent,
                               schedulers=schedulers, inputs=inputs, on_text_input=poller.note_input,
                               speakers=speakers)
                routes[user] = route
                tasks.append(group.create_task(route.run()))
            return route

        async def prepare_timer(row: CalendarTimerRow) -> Callable[[MessageDelivery], bool] | None:
            user = parse_open_id(row.peer_open_id)
            if stopping or user is None or user == account or private_session_id(user) != row.session_id:
                return None
            route = route_for(user)
            return route.submit_timer if await route.prepare_agent(retry_storage=True) else None

        timer_task = group.create_task(calendar_timers.run(prepare_timer)) if calendar_timers is not None else None

        def stop_timers() -> None:
            nonlocal stopping
            if not stopping:
                stopping = True
                if calendar_timers is not None and timer_task is not None:
                    calendar_timers.stop()
                    timer_task.cancel()
                # 必须在轮询器可能异步收尾前撤销入口；实际路由收尾等定时任务退出。
                for route in routes.values():
                    route.stop_accepting()

        poller = FeishuPoller(discovery, account=account, history=history, private_started_ms=started_ms,
                              clock=time,
                              notify_user=lambda user: route_for(user).notify_inbound(), before_close=stop_timers)
        if incoming is not None:
            tasks.append(group.create_task(incoming.run(route_for)))
        try:
            await poller.run()
        finally:
            stop_timers()
            try:
                if timer_task is not None:
                    await asyncio.gather(timer_task, return_exceptions=True)
            finally:
                for task in tasks:
                    if not task.cancelling():
                        task.cancel()
