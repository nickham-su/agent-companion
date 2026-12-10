"""组装同一主 Agent 下的运行时，处理异步委派、状态查询与直属回投。"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import json
import logging
from sqlite3 import Error as SQLiteError
from typing import Any

from ..config import ConfigError, RuntimeSettings
from ..protocol import AgentReply, Channel, DelegatedInput, Message, MessageDelivery, Model, ToolSpec
from ..session_scheduler import SessionScheduler, SessionSchedulers
from ..storage.sqlite import Agent, AgentRoleUnavailable, History, SingletonAgentConflict
from ..workspace import Workspace
from .bash import BASH_TOOL_NAME, Bash
from .calendar_timers import SET_CALENDAR_TIMER_TOOL_NAME
from .compaction import Compactions
from .end_run import END_RUN_TOOL, END_RUN_TOOL_NAME
from .engine import Runtime
from .history_tools import READ_HISTORY, SEARCH_HISTORY, make_history_tools
from .send_text import SEND_TEXT_TOOL_NAME, TextSendBinding, make_send_text_tool
from .speaker_tools import SPEAKER_TOOL_NAMES
from .sqlite_access import SQLiteAccess
from .timers import CANCEL_TIMER_TOOL_NAME, LIST_TIMERS_TOOL_NAME, SET_TIMER_TOOL_NAME, ListCalendarTimers, Timers
from .tools import Tool, ToolContext, Tools
from .view_image import VIEW_IMAGE_TOOL


_LOG = logging.getLogger(__name__)
DELEGATE_TOOL_NAME = "delegate_to_agent"
GET_AGENT_STATUS_TOOL_NAME = "get_agent_status"
AGENT_TOOL_NAMES = frozenset({
    SEND_TEXT_TOOL_NAME, END_RUN_TOOL_NAME, GET_AGENT_STATUS_TOOL_NAME,
    SEARCH_HISTORY, READ_HISTORY,
    *SPEAKER_TOOL_NAMES,
    DELEGATE_TOOL_NAME, SET_TIMER_TOOL_NAME, SET_CALENDAR_TIMER_TOOL_NAME, CANCEL_TIMER_TOOL_NAME, LIST_TIMERS_TOOL_NAME,
    BASH_TOOL_NAME, VIEW_IMAGE_TOOL.spec.name,
})


@dataclass(frozen=True, slots=True)
class AgentRole:
    instructions: str | None = field(repr=False)
    tools: tuple[str, ...] = ()
    description: str = ""
    model_id: str | None = None  # 内置/替身角色可不引用生产档案。
    singleton: bool = False
    quick_reply_mode: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.quick_reply_mode, bool):
            raise ConfigError("quick_reply_mode 必须为布尔值 true 或 false")
        if self.quick_reply_mode and END_RUN_TOOL_NAME not in self.tools:
            raise ConfigError("quick_reply_mode 启用时必须在 tools 中声明 end_run")


@dataclass(frozen=True, slots=True)
class ModelBinding:
    model: Model
    settings: RuntimeSettings
    thinking: bool = False
    origin: bytes | None = field(default=None, repr=False)


def demo_roles() -> dict[str, AgentRole]:
    return {
        "main": AgentRole(None, (DELEGATE_TOOL_NAME, SET_TIMER_TOOL_NAME, CANCEL_TIMER_TOOL_NAME)),
        "general": AgentRole("你是内部子 Agent。完成提交的任务，并将结果回复给直属父级。",
                             description="执行独立的分析或撰写任务"),
    }


@dataclass(slots=True)
class _Binding:
    runtime: Runtime
    scheduler: SessionScheduler
    owner: object
    revoke: Callable[[], None]


class AgentTree:
    """一个已绑定主路由的 Agent 树；各 Agent 的唯一工作队列由 Runtime 持有。"""

    def __init__(self, root: Agent, history: History, models: Mapping[str, ModelBinding], *, roles: Mapping[str, AgentRole],
                 schedulers: SessionSchedulers,
                 retry_sqlite_locks: bool, compactions: Compactions, workspace: Workspace | None = None,
                 text_binding: TextSendBinding | None = None, root_tools: tuple[Tool, ...] = (),
                 cancel_root_calendar: Callable[[str], Awaitable[bool]] | None = None,
                 list_root_calendar: ListCalendarTimers | None = None) -> None:
        self._root = root
        self._history = history
        self._models = dict(models)
        self._roles = dict(roles)
        self._schedulers = schedulers
        self._retry_sqlite_locks = retry_sqlite_locks
        self._compactions = compactions
        self._bindings: dict[str, _Binding] = {}
        self._closed = False
        self._workspace = workspace
        self._text_binding = text_binding
        self._root_tools = root_tools
        self._cancel_root_calendar = cancel_root_calendar
        self._list_root_calendar = list_root_calendar
        self._send_text_tool = make_send_text_tool(text_binding)
        self._bash = Bash()  # 主、子 Agent 共用关停状态，不共用执行锁。
        self._sqlite = SQLiteAccess(retry_locks=retry_sqlite_locks, stopped=lambda: self._closed)
        self._history_tools = make_history_tools(history, self._sqlite)
        self._role_singletons = {name: role.singleton for name, role in self._roles.items() if name != "main"}
        self._delegate_tool = self._make_delegate_tool()
        self._status_tool = Tool(ToolSpec(
            GET_AGENT_STATUS_TOOL_NAME,
            "立即查询直属子 Agent 的状态快照：running（有活动运行）、queued（无活动运行但有待处理输入）"
            "或 idle（两者皆无）。run_id 只用于比较是否是同一次运行，已结算的工具轮数 completed_tool_rounds "
            "仅供参考；无活动运行时两者均为 null。",
            {
                "type": "object",
                "properties": {"agent_id": {"type": "string", "description": "直属子 Agent 的 ID"}},
                "required": ["agent_id"],
                "additionalProperties": False,
            },
        ), self._get_agent_status, reject_duplicate_keys=True)

    def _make_delegate_tool(self) -> Tool:
        role_property: dict[str, Any] = {"type": "string", "description": "按角色委派：普通角色新建，单例角色自动复用"}
        if self._role_singletons:
            names = sorted(self._role_singletons)
            choices = "；".join(f"{name}：{self._roles[name].description}"
                               + ("（单例）" if self._role_singletons[name] else "") for name in names)
            role_property["enum"] = names
            availability = f"按 agent 选择角色：{choices}。普通角色每次新建；单例角色在同一直属父 Agent 下首次创建，之后总是复用。"
        else:
            availability = "当前没有可用于创建子 Agent 的角色。"
        return Tool(ToolSpec(
            DELEGATE_TOOL_NAME,
            "将工作异步委派给直属子 Agent。工具立即返回受理状态和 agent_id，回复随后作为内部输入送达。"
            f"{availability}也可按 agent_id 复用已知的直属子 Agent；agent 和 agent_id 必须且只能提供一个。",
            {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "任务与必要上下文"},
                    "agent": role_property,
                    "agent_id": {"type": "string", "description": "复用已存在的直属子 Agent"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        ), self._delegate)

    def bind_root(self, channel: Channel, owner: object) -> Runtime:
        return self._bind(self._root, channel=channel, owner=owner).runtime

    def _bind(self, agent: Agent, *, channel: Channel | None = None, owner: object | None = None) -> _Binding:
        if self._closed:
            raise RuntimeError("agent tree is closed")
        scheduler = self._schedulers.get_or_create(agent.session_id)
        reserved_here = owner is None
        if owner is None:
            owner = scheduler.reserve_agent()
        try:
            role = self._roles[agent.role_id]
            timers = None
            available = {DELEGATE_TOOL_NAME: self._delegate_tool, BASH_TOOL_NAME: self._bash.tool,
                         GET_AGENT_STATUS_TOOL_NAME: self._status_tool,
                         VIEW_IMAGE_TOOL.spec.name: VIEW_IMAGE_TOOL, SEND_TEXT_TOOL_NAME: self._send_text_tool,
                         END_RUN_TOOL_NAME: END_RUN_TOOL}
            available.update((tool.spec.name, tool) for tool in self._history_tools)
            if agent.parent_agent_id is None:
                available.update((tool.spec.name, tool) for tool in self._root_tools)
            if any(name in role.tools for name in (SET_TIMER_TOOL_NAME, CANCEL_TIMER_TOOL_NAME, LIST_TIMERS_TOOL_NAME)):
                timers = Timers(agent.session_id, scheduler.submit_internal,
                                cancel_calendar=self._cancel_root_calendar if agent.parent_agent_id is None else None,
                                list_calendar=self._list_root_calendar if agent.parent_agent_id is None else None)
                available.update((tool.spec.name, tool) for tool in timers.tools)
            tools = Tools(available[name] for name in role.tools if name in available)
            parent_id = agent.parent_agent_id

            def reply_to_parent(notice: AgentReply) -> bool:
                parent = self._bindings.get(parent_id) if parent_id is not None else None
                if self._closed or parent is None:
                    return False
                if parent.runtime.input_retry_forbidden:
                    _LOG.warning("agent reply not delivered; reason=parent_input_retry_forbidden "
                                 "agent=%s run=%s parent=%s",
                                 notice.agent_id, notice.run_id, parent_id)
                    return False
                return parent.scheduler.submit_internal(MessageDelivery(notice.to_history_message(), "trigger"))

            model = self._models[agent.role_id]
            runtime = Runtime(agent.session_id, self._history, model.model, channel, tools=tools,
                              settings=model.settings, thinking=model.thinking, model_origin=model.origin,
                              instructions=role.instructions, quick_reply_mode=role.quick_reply_mode,
                              retry_sqlite_locks=self._retry_sqlite_locks, compactions=self._compactions,
                              workspace=self._workspace, agent=agent,
                              reply_to_parent=reply_to_parent if parent_id is not None else None)
            revoke = scheduler.bind(runtime.submit_messages, owner=owner,
                                    agent_id=agent.agent_id, agent_kind="main" if parent_id is None else "child",
                                    trigger=runtime.trigger_run if parent_id is None else None,
                                    on_revoke=timers.close if timers is not None else None)
            binding = self._bindings[agent.agent_id] = _Binding(runtime, scheduler, owner, revoke)
            return binding
        except BaseException:
            if reserved_here:
                self._schedulers.release_child(agent.session_id, scheduler, owner)
            raise

    async def _get_agent_status(self, args: dict[str, Any], context: ToolContext) -> str:
        target_id = args.get("agent_id")
        if args.keys() != {"agent_id"} or not isinstance(target_id, str) or not target_id.strip():
            return '{"error":"invalid_arguments"}'
        try:
            target_id.encode("utf-8")
        except UnicodeEncodeError:
            return '{"error":"invalid_arguments"}'

        parent = self._bindings.get(context.agent_id) if context.agent_id is not None else None
        if parent is None or parent.runtime.session_id != context.session_id:
            return '{"error":"unknown_child_agent"}'
        try:
            child = self._history.agent(target_id, wait_for_lock=False)
        except SQLiteError as exc:
            _LOG.warning("agent status read failed; error_type=%s", type(exc).__name__)
            return '{"error":"status_unavailable"}'
        if child is None or child.parent_agent_id != context.agent_id:
            return '{"error":"unknown_child_agent"}'

        binding = self._bindings.get(child.agent_id)
        active = binding.runtime.active_run if binding is not None else None
        status = "running" if active is not None else (
            "queued" if binding is not None and binding.runtime.has_pending_messages else "idle")
        return json.dumps({
            "agent_id": child.agent_id,
            "status": status,
            "run_id": active.run_id if active is not None else None,
            "completed_tool_rounds": active.completed_tool_rounds if active is not None else None,
        })

    async def _delegate(self, args: dict[str, Any], context: ToolContext) -> str:
        if self._closed:
            return '{"error":"delegation_closed"}'
        parent = self._bindings.get(context.agent_id) if context.agent_id is not None else None
        if parent is None or parent.runtime.session_id != context.session_id:
            return '{"error":"unknown_delegating_agent"}'
        prompt = args.get("prompt")
        if (args.keys() - {"prompt", "agent", "agent_id"}
                or not isinstance(prompt, str) or not prompt.strip()
                or ("agent" in args) == ("agent_id" in args)):
            return '{"error":"invalid_arguments"}'
        # SQLite 和 UTF-8 传输都不能写入孤立代理项。
        try:
            prompt.encode("utf-8")
        except UnicodeEncodeError:
            return '{"error":"invalid_arguments"}'
        role_id = target_id = None
        if "agent" in args:
            role_id = args["agent"]
            if not isinstance(role_id, str) or not role_id.strip():
                return '{"error":"invalid_arguments"}'
            if role_id not in self._role_singletons:
                return '{"error":"unknown_agent_role"}'
        else:
            target_id = args["agent_id"]
            if not isinstance(target_id, str) or not target_id.strip():
                return '{"error":"invalid_arguments"}'
            try:
                target_id.encode("utf-8")
            except UnicodeEncodeError:
                return '{"error":"invalid_arguments"}'
            # 只读预检不争用写锁；受理事务仍重新校验归属、角色与单例约束。
            child = await self._sqlite.write_input(lambda: self._history.agent(target_id))
            if child is None or child.parent_agent_id != context.agent_id:
                return '{"error":"unknown_child_agent"}'
            if child.role_id not in self._role_singletons:
                return '{"error":"agent_role_unavailable"}'

        try:
            accepted = await self._sqlite.write_input(lambda: self._history.accept_delegation(
                context.agent_id, context.run_id, context.call_id, role_id=role_id, agent_id=target_id,
                role_singletons=self._role_singletons))
        except AgentRoleUnavailable:
            return '{"error":"agent_role_unavailable"}'
        except SingletonAgentConflict:
            return '{"error":"singleton_agent_conflict"}'
        if accepted is None:
            return '{"error":"unknown_child_agent"}'
        child, delegation = accepted
        try:
            if self._closed:
                raise RuntimeError("agent tree is closed")
            binding = self._bindings.get(child.agent_id) or self._bind(child)
            if binding.runtime.input_retry_forbidden:
                raise RuntimeError("agent input cannot be safely retried")
            binding.scheduler.session_input((MessageDelivery(
                Message("user", prompt), "trigger", delegation=DelegatedInput(delegation.delegation_id)),))
        except Exception as exc:
            _LOG.warning("delegation handoff failed; delegation=%s error_type=%s",
                         delegation.delegation_id, type(exc).__name__)
            cleanup = SQLiteAccess(retry_locks=self._retry_sqlite_locks, stopped=lambda: False)
            await cleanup.write_input(lambda: self._history.interrupt_delegation(
                delegation.delegation_id, reason="delegation_handoff_failed"))
            return '{"error":"delegation_handoff_failed"}'
        _LOG.debug("delegation accepted; agent=%s delegation=%s parent_run=%s",
                   child.agent_id, delegation.delegation_id, context.run_id)
        return json.dumps({"status": "accepted", "agent_id": child.agent_id})

    async def wait_idle(self) -> None:
        """供离线验收使用：等待包括回投唤起的运行均停止。"""
        while True:
            await asyncio.gather(*(binding.runtime.wait_idle() for binding in self._bindings.values()))
            if all(binding.runtime.idle for binding in self._bindings.values()):
                return

    def stop_accepting(self) -> None:
        self._closed = True
        if self._text_binding is not None:
            self._text_binding.revoke()
        self._bash.stop_accepting()
        for binding in self._bindings.values():
            binding.runtime.stop_accepting()
            # 保留所有权，直到异步关停与状态收尾完成。
            binding.revoke()

    async def close(self) -> None:
        self.stop_accepting()
        bindings = tuple(self._bindings.values())
        try:
            outcomes = await asyncio.gather(*(binding.runtime.close() for binding in bindings), return_exceptions=True)
        finally:
            try:
                cleanup = SQLiteAccess(retry_locks=self._retry_sqlite_locks, stopped=lambda: False)
                await cleanup.write_input(lambda: self._history.interrupt_agent_tree(self._root.agent_id,
                                                                                     reason="shutdown"))
            finally:
                for binding in bindings:
                    if binding.runtime.agent != self._root:
                        self._schedulers.release_child(binding.runtime.session_id, binding.scheduler,
                                                       binding.owner)
                self._bindings.clear()
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
