"""组装主运行时与内部委派；模型和用户通道由入口注入。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Mapping
from contextlib import asynccontextmanager, closing, nullcontext
from functools import partial
from hashlib import sha256
import json
from math import ceil
from time import time
from typing import TYPE_CHECKING, Protocol

from .channels.feishu.channel import private_session_id
from .channels.feishu.cli import FeishuDiscovery, parse_open_id
from .config import FeishuSettings, Settings
from .feishu_private import run_private_chats
from .models.decision import DecisionModel
from .protocol import Channel, ChannelUser, Model, TextSender
from .runtime.calendar_timers import CalendarTimers
from .runtime.compaction import Compactions
from .runtime.engine import Runtime
from .runtime.send_text import TextSendBinding
from .runtime.speaker_tools import make_speaker_tools
from .runtime.sqlite_access import SQLiteAccess
from .runtime.subtasks import AgentRole, AgentTree, ModelBinding
from .runtime.tools import Tool
from .session_scheduler import SessionSchedulers
from .speech.asr import ASRAdapter, ASRCapabilities, FileASR, StreamingASR, StreamingHotwordASR, StreamingSnapshotASR
from .speech.speaker import CampPlus, SpeakerProfiles
from .speech.tts import StreamingTTS
from .speech.vad import VoiceSetupError
from .storage.sqlite import Agent, History
from .workspace import Workspace

ModelSource = Model | Mapping[str, ModelBinding]

if TYPE_CHECKING:
    from .speech.audio import AudioDevice
    from .speech.voice import VoiceChannel


async def _finish_agent_cleanup(cleanups: list[Awaitable[None]]) -> None:
    pending = asyncio.gather(*cleanups, return_exceptions=True)
    cancelled = None
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError as exc:
            # 调用者可被反复取消；必须等 shutdown 写入结束才能放开该会话。
            cancelled = exc
    outcomes = pending.result()
    if cancelled is not None:
        raise cancelled
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


@asynccontextmanager
async def running_agent(
    settings: Settings, history: History, model: ModelSource, channel: Channel, *,
    session_id: str, roles: Mapping[str, AgentRole], agent: Agent | None = None,
    user: ChannelUser | None = None, text_sender: TextSender | None = None,
    retry_sqlite_locks: bool = False, compactions: Compactions | None = None,
    schedulers: SessionSchedulers | None = None, root_tools: tuple[Tool, ...] = (),
    calendar_timers: CalendarTimers | None = None,
) -> AsyncIterator[tuple[Runtime, AgentTree]]:
    """组装一条主路由的 Agent 树；注入的压缩管理器由应用入口关闭。"""
    if schedulers is None:
        schedulers = SessionSchedulers()
    scheduler = schedulers.get_or_create(session_id)
    owner = scheduler.reserve_agent()
    text_binding = TextSendBinding(text_sender)
    tree = None
    owns_compactions = compactions is None
    try:
        if isinstance(model, Mapping):
            models = model
        else:
            # 离线演示与测试可以直接注入模型，不依赖正式角色档案。
            binding = ModelBinding(model, settings.runtime)
            models = dict.fromkeys(roles, binding)
        sqlite = SQLiteAccess(retry_locks=retry_sqlite_locks, stopped=lambda: False)
        if agent is None:
            agent = await sqlite.write_input(lambda: history.ensure_main_agent(session_id))
        if agent.session_id != session_id or agent.parent_agent_id is not None:
            raise ValueError("main agent does not match route")
        await sqlite.write_input(lambda: history.interrupt_agent_tree(agent.agent_id, reason="restart"))
        if compactions is None:
            compactions = Compactions(history)
        workspace = None
        if user is not None:
            workspace = Workspace.for_user(settings.workspace_root, user.key)
        cancel_root_calendar = None
        list_root_calendar = None
        if (calendar_timers is not None and user is not None and parse_open_id(user.key) is not None
                and private_session_id(user) == session_id):
            root_tools += (calendar_timers.tool(session_id, user),)

            async def cancel_bound_calendar(timer_id: str) -> bool:
                return await calendar_timers.cancel(session_id, timer_id)
            cancel_root_calendar = cancel_bound_calendar
            list_root_calendar = partial(calendar_timers.list_active, session_id)

        tree = AgentTree(agent, history, models, roles=roles,
                         schedulers=schedulers, text_binding=text_binding,
                           retry_sqlite_locks=retry_sqlite_locks, compactions=compactions, workspace=workspace,
                           root_tools=root_tools, cancel_root_calendar=cancel_root_calendar,
                           list_root_calendar=list_root_calendar)
        yield tree.bind_root(channel, owner), tree
    finally:
        try:
            # 首次让出循环前关停全部入口；异步收尾完成前保留会话所有权。
            cleanups = []
            if tree is None:
                text_binding.revoke()
            else:
                tree.stop_accepting()
                cleanups.append(tree.close())
            if owns_compactions and compactions is not None:
                compactions.stop()
                cleanups.append(compactions.close())
            await _finish_agent_cleanup(cleanups)
        finally:
            scheduler.release_agent(owner)


def feishu_settings(settings: Settings) -> FeishuSettings:
    feishu = settings.feishu
    if feishu is None:
        raise ValueError("missing Feishu settings")
    return feishu


def private_feishu_identity(account: ChannelUser) -> str:
    # 保持已经绑定数据库的账号指纹不变。
    encoded = json.dumps(("private", account.key), separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


class _RunPrivateFeishu(Protocol):
    def __call__(self, model: ModelSource, asr: ASRAdapter | ASRCapabilities, tts: StreamingTTS | None, *,
                 decision: DecisionModel | None = None) -> Awaitable[None]: ...


@asynccontextmanager
async def prepare_private_feishu(
    settings: Settings, history: History | None = None, *, roles: Mapping[str, AgentRole],
    discovery: FeishuDiscovery | None = None,
) -> AsyncIterator[tuple[History, _RunPrivateFeishu]]:
    """查一次 CLI 登录账号后绑定数据库；仅负责关闭本函数打开的库。"""
    feishu = feishu_settings(settings)
    if discovery is None:
        discovery = FeishuDiscovery(feishu.cli, timeout=feishu.cli_timeout)
    # 账号查询期间到达的新消息也纳入首次扫描。
    candidate_ms = ceil(time() * 1000)
    account = await discovery.account_user()
    identity = private_feishu_identity(account)
    with (closing(History(settings.database, feishu_private_owner=identity))
          if history is None else nullcontext(history)) as db:
        started_ms = db.bind_feishu_private(identity, started_ms=candidate_ms)

        async def run(model: ModelSource, asr: ASRAdapter | ASRCapabilities, tts: StreamingTTS | None, *,
                      decision: DecisionModel | None = None) -> None:
            capabilities = asr if isinstance(asr, ASRCapabilities) else asr.capabilities()
            file_asr = capabilities.file
            if file_asr is None:
                raise VoiceSetupError("feishu_file_asr_required")
            if (feishu.mode == "voice" and decision is not None
                    and (capabilities.streaming is None or capabilities.streaming_snapshots is None)):
                raise VoiceSetupError("decision_model_requires_streaming_asr_snapshots")
            sqlite = SQLiteAccess(retry_locks=True, stopped=lambda: False)
            await sqlite.write_input(lambda: db.interrupt_agent_work(reason="restart"))
            incoming = None
            speakers = None
            if feishu.mode == "voice":
                if tts is None:
                    raise VoiceSetupError("voice_tts_settings_required")
                _check_voice_settings(settings)
                from .channels.feishu.macos_calls import MacCallDesktop
                from .feishu_calls import IncomingCalls

                desktop = MacCallDesktop()
                speaker_model, reject_threshold = settings.voice.speaker_model, settings.voice.speaker_reject_threshold
                if speaker_model is not None and reject_threshold is not None:
                    speakers = SpeakerProfiles(db, identity, threshold=reject_threshold, embed=CampPlus(speaker_model))

                async def prepare_voice() -> tuple[VoiceChannel, AudioDevice]:
                    # VAD 的音频状态只属于本通，即使上一通的推理线程仍在退出。
                    decision_options = ({"decision": decision, "streaming_snapshots": capabilities.streaming_snapshots}
                                        if decision is not None else {})
                    return await asyncio.to_thread(_make_voice, settings, file_asr, tts,
                                                    streaming=capabilities.streaming,
                                                    streaming_hotwords=capabilities.streaming_hotwords,
                                                    **decision_options)

                incoming = IncomingCalls(desktop, discovery, prepare_voice, account=account,
                                         idle_timeout=settings.voice.idle_timeout, copy_text=feishu.voice_text_copy)
            compactions = Compactions(db)
            schedulers = SessionSchedulers()
            calendar_timers = CalendarTimers(db.calendar_timers)
            try:
                await run_private_chats(
                    discovery, db, file_asr, account=account, started_ms=started_ms, incoming=incoming,
                    schedulers=schedulers, workspace_root=settings.workspace_root, speakers=speakers,
                    calendar_timers=calendar_timers,
                    open_agent=lambda agent, channel, user: running_agent(
                        settings, db, model, channel, session_id=agent.session_id, agent=agent, roles=roles, user=user,
                        text_sender=channel.send_plain_text, retry_sqlite_locks=True,
                        compactions=compactions, schedulers=schedulers, calendar_timers=calendar_timers,
                        root_tools=(make_speaker_tools(speakers, user, session_id=agent.session_id,
                                                       agent_id=agent.agent_id, sqlite=sqlite,
                                                       send_text=channel.send_plain_text)
                                    if speakers is not None else ())))
            finally:
                await compactions.close()

        yield db, run


async def run_feishu(settings: Settings, history: History, model: Model, asr: ASRAdapter | FileASR, *,
                     roles: Mapping[str, AgentRole], tts: StreamingTTS | None = None,
                     discovery: FeishuDiscovery | None = None) -> None:
    # 保留直接注入旧文件适配器的入口；提供能力查询时走和正式启动相同的选择。
    discover = getattr(asr, "capabilities", None)
    capabilities = discover() if discover is not None else ASRCapabilities(file=asr)
    async with prepare_private_feishu(settings, history, discovery=discovery, roles=roles) as (_, run_private):
        await run_private(model, capabilities, tts)


def _check_voice_settings(settings: Settings) -> None:
    voice = settings.voice
    if settings.asr is None:
        raise VoiceSetupError("voice_asr_settings_required")
    if voice.input_device is None or voice.output_device is None:
        raise VoiceSetupError("voice_input_and_output_devices_required")
    if voice.vad_model is None:
        raise VoiceSetupError("voice_vad_model_required")


def _make_voice(settings: Settings, asr: FileASR, tts: StreamingTTS, *,
                streaming: StreamingASR | None = None,
                streaming_hotwords: StreamingHotwordASR | None = None,
                streaming_snapshots: StreamingSnapshotASR | None = None,
                decision: DecisionModel | None = None) -> tuple[VoiceChannel, AudioDevice]:
    from .channels.audio.macos import MacAudioDevice
    from .speech.vad import SileroVAD
    from .speech.voice import VoiceChannel

    voice = settings.voice
    assert settings.asr is not None
    assert voice.input_device is not None and voice.output_device is not None and voice.vad_model is not None
    audio = MacAudioDevice(voice.input_device, voice.output_device, voice.output_sample_rate)
    vad = SileroVAD(voice.vad_model)
    return VoiceChannel(asr, tts, vad, voice, asr_timeout=settings.asr_timeout,
                         max_audio_seconds=settings.asr.max_audio_seconds, streaming=streaming,
                         streaming_hotwords=streaming_hotwords, streaming_snapshots=streaming_snapshots,
                         decision=decision), audio
