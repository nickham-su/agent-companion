"""主会话的进程内定时器；到期仅向当前绑定的调度器交接内部输入。"""

from asyncio import TimerHandle, get_running_loop
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import blake2s
import json
import logging
from math import isfinite
import re
from secrets import compare_digest, token_bytes, token_hex
from typing import Any

from ..protocol import MessageDelivery, TimerFired, ToolSpec
from .tools import Tool, ToolContext


_LOG = logging.getLogger(__name__)
SET_TIMER_TOOL_NAME = "set_timer"
CANCEL_TIMER_TOOL_NAME = "cancel_timer"
LIST_TIMERS_TOOL_NAME = "list_timers"
_INVALID_ARGUMENTS = '{"error":"invalid_arguments"}'
_MIN_INTERVAL_SECONDS = 30
_MAX_REPEAT_FIRES = 100
_MAX_ACTIVE_TIMERS = 8
_LIST_CURSOR_PATTERN = re.compile(r"([1-9][0-9]{0,18})\.[0-9a-f]{32}")
_LIST_CURSOR_MAX_LENGTH = 52  # 19 位偏移量、分隔点、32 位摘要。
_LIST_PAGE_BYTES = 7 * 1024  # 低于公共工具的 8 KiB 限额。
# 给 JSON 外层及最长续页游标保留字节；末页不需要用完预留空间。
_LIST_ITEMS_BYTES = _LIST_PAGE_BYTES - len('{"timers":[],"next_cursor":""}') - _LIST_CURSOR_MAX_LENGTH
_SET_TIMER = ToolSpec(
    SET_TIMER_TOOL_NAME,
    "登记会话定时器，立即返回 timer_id，不等待到期。到期后模型会收到内部定时器事件，"
    f"可稍晚处理。同一会话最多 {_MAX_ACTIVE_TIMERS} 个活跃定时器。",
    {
        "type": "object",
        "properties": {
            "interval_seconds": {
                "type": "number", "minimum": _MIN_INTERVAL_SECONDS,
                "description": f"首次触发的等待秒数，至少 {_MIN_INTERVAL_SECONDS} 秒；循环时也是后续触发的间隔",
            },
            "mode": {"type": "string", "enum": ["once", "repeat"], "default": "once"},
            "max_fires": {"type": "integer", "minimum": 1, "maximum": _MAX_REPEAT_FIRES,
                          "description": "循环模式必填的最大触发次数；单次模式不要传"},
            "message": {"type": "string", "description": "可选，到期时传给模型的内容"},
        },
        "required": ["interval_seconds"],
        "additionalProperties": False,
    },
)
_CANCEL_TIMER = ToolSpec(
    CANCEL_TIMER_TOOL_NAME,
    "用 timer_id 取消本会话定时器的后续触发，不撤回已经投递的事件。"
    "定时器事件触发的运行也可调用；已完成、已取消或找不到时返回 not_active。",
    {
        "type": "object",
        "properties": {"timer_id": {"type": "string", "minLength": 1}},
        "required": ["timer_id"],
        "additionalProperties": False,
    },
)
_LIST_TIMERS = ToolSpec(
    LIST_TIMERS_TOOL_NAME,
    "只读列出本会话有效的间隔和日历定时器，按下次触发时间排序。首次传 {}；"
    "有 next_cursor 时用 cursor 继续查询，直到响应不含 next_cursor。"
    "若返回 stale_cursor，须丢弃旧结果并从 {} 重新开始。"
    "fire_count 是已处理的触发次数，不表示消息已送达。",
    {"type": "object", "properties": {"cursor": {"type": "string", "maxLength": _LIST_CURSOR_MAX_LENGTH,
                                                  "description": "上一页返回的 next_cursor；首页省略。"}},
     "additionalProperties": False},
)

ListCalendarTimers = Callable[[], Awaitable[list[tuple[datetime, dict[str, Any]]]]]


def _timer_page(items: list[dict[str, Any]], session_id: str, key: bytes, cursor: re.Match[str] | None) -> str:
    # 游标绑定会话、排序后的完整 ID 列表以及偏移量；任一变化都不能继续旧页。
    order = json.dumps([session_id, [entry["timer_id"] for entry in items]], separators=(",", ":"))
    digest = blake2s(order.encode("ascii"), key=key, digest_size=16)

    def signed_offset(index: int) -> str:
        offset = str(index)
        signed = digest.copy()
        signed.update(offset.encode("ascii"))
        return f"{offset}.{signed.hexdigest()}"

    start = 0
    if cursor is not None:
        start = int(cursor[1])
        if start >= len(items) or not compare_digest(cursor[0], signed_offset(start)):
            return '{"error":"stale_cursor"}'

    def serialize(entry: dict[str, Any]) -> str:
        return json.dumps(entry, ensure_ascii=False, separators=(",", ":"))

    used = 0
    parts: list[str] = []
    for index in range(start, len(items)):
        entry = items[index]
        serialized = serialize(entry)
        size = len(serialized.encode("utf-8"))
        if size > _LIST_ITEMS_BYTES and "schedule" in entry:
            # 极端时区名称等也不能挤掉整个计划；保留 ID，并明确只返回规则摘要。
            summary = dict(entry)
            schedule = summary.pop("schedule")
            summary["schedule_preview"] = {"frequency": schedule["frequency"]}
            serialized = serialize(summary)
            size = len(serialized.encode("utf-8"))
        if size > _LIST_ITEMS_BYTES:
            raise ValueError("timer listing entry exceeds page budget")
        consumed = size + bool(parts)  # 条目间的逗号。
        if used + consumed > _LIST_ITEMS_BYTES:
            break
        parts.append(serialized)
        used += consumed

    end = start + len(parts)
    tail = f',"next_cursor":"{signed_offset(end)}"' if end < len(items) else ""
    return '{"timers":[' + ",".join(parts) + "]" + tail + "}"


@dataclass(slots=True)
class _Timer:
    interval: float
    repeat: bool
    max_fires: int
    message: str | None = field(repr=False)
    fire_count: int = 0
    handle: TimerHandle | None = None


class Timers:
    """一条会话绑定下的工具和回调，仅由同一个事件循环驱动。"""

    def __init__(self, session_id: str, submit: Callable[[MessageDelivery], bool], *,
                 cancel_calendar: Callable[[str], Awaitable[bool]] | None = None,
                 list_calendar: ListCalendarTimers | None = None) -> None:
        self._session_id = session_id
        self._submit = submit
        self._cancel_calendar = cancel_calendar
        self._list_calendar = list_calendar
        self._loop = get_running_loop()
        self._id_prefix = f"t-{token_hex(5)}"
        self._list_cursor_key = token_bytes(16)
        self._next_id = 1
        self._active: dict[str, _Timer] = {}
        self._closed = False
        self.tools = (Tool(_SET_TIMER, self._set), Tool(_CANCEL_TIMER, self._cancel),
                      Tool(_LIST_TIMERS, self._list, reject_duplicate_keys=True))

    async def _set(self, args: dict[str, Any], context: ToolContext) -> str:
        if context.session_id != self._session_id:
            return '{"error":"not_parent_session"}'
        if self._closed:
            return '{"error":"timers_closed"}'

        interval = args.get("interval_seconds")
        mode = args.get("mode", "once")
        if (args.keys() - {"interval_seconds", "mode", "max_fires", "message"}
                or type(interval) not in (int, float) or mode not in ("once", "repeat")):
            return _INVALID_ARGUMENTS
        try:
            interval = float(interval)
        except OverflowError:
            return _INVALID_ARGUMENTS
        if not isfinite(interval) or interval < _MIN_INTERVAL_SECONDS:
            return _INVALID_ARGUMENTS
        repeat = mode == "repeat"
        if repeat:
            max_fires = args.get("max_fires")
            if type(max_fires) is not int or not 1 <= max_fires <= _MAX_REPEAT_FIRES:
                return _INVALID_ARGUMENTS
        else:
            if "max_fires" in args:
                return _INVALID_ARGUMENTS
            max_fires = 1
        message = args.get("message")
        if "message" in args and not isinstance(message, str):
            return _INVALID_ARGUMENTS
        if len(self._active) >= _MAX_ACTIVE_TIMERS:
            return '{"error":"timer_capacity_reached"}'

        timer_id = f"{self._id_prefix}-{self._next_id}"
        self._next_id += 1
        timer = _Timer(interval, repeat, max_fires, message)
        timer.handle = self._loop.call_later(timer.interval, self._fire, timer_id)
        self._active[timer_id] = timer
        return json.dumps({"status": "accepted", "timer_id": timer_id})

    def _fire(self, timer_id: str) -> None:
        timer = self._active.get(timer_id)
        if timer is None:
            return
        timer.handle = None
        count = timer.fire_count + 1
        event = TimerFired(timer_id, count, timer.max_fires, timer.repeat, timer.message)
        try:
            accepted = self._submit(MessageDelivery(event.to_history_message(), "trigger"))
        except Exception as exc:
            _LOG.warning("timer event submission failed; error_type=%s", type(exc).__name__)
            accepted = False
        if not accepted or count == timer.max_fires:
            self._active.pop(timer_id, None)
        elif self._active.get(timer_id) is timer:
            timer.fire_count = count
            # 从实际交接开始等下一段间隔；延误后不补发积压的触发。
            timer.handle = self._loop.call_later(timer.interval, self._fire, timer_id)

    async def _cancel(self, args: dict[str, Any], context: ToolContext) -> str:
        timer_id = args.get("timer_id")
        if args.keys() != {"timer_id"} or not isinstance(timer_id, str) or not timer_id.strip():
            return _INVALID_ARGUMENTS
        if context.session_id != self._session_id:
            return '{"status":"not_active"}'
        timer = self._active.pop(timer_id, None)
        if timer is None:
            if not self._closed and self._cancel_calendar is not None and await self._cancel_calendar(timer_id):
                return '{"status":"cancelled"}'
            return '{"status":"not_active"}'
        if timer.handle is not None:
            timer.handle.cancel()
        return '{"status":"cancelled"}'

    async def _list(self, args: dict[str, Any], context: ToolContext) -> str:
        if args.keys() - {"cursor"}:
            return _INVALID_ARGUMENTS
        cursor = None
        if "cursor" in args:
            raw = args["cursor"]
            if (not isinstance(raw, str) or len(raw) > _LIST_CURSOR_MAX_LENGTH
                    or (cursor := _LIST_CURSOR_PATTERN.fullmatch(raw)) is None):
                return _INVALID_ARGUMENTS
        if context.session_id != self._session_id:
            return '{"error":"not_parent_session"}'
        if self._closed:
            return '{"error":"timers_closed"}'

        calendar = await self._list_calendar() if self._list_calendar is not None else []
        if self._closed:
            return '{"error":"timers_closed"}'
        # 一对时钟读数用于整表排序；已到期的条目保留原排序值。
        wall_now = datetime.now(UTC)
        loop_now = self._loop.time()
        items = [((planned - wall_now).total_seconds(), entry) for planned, entry in calendar]
        for timer_id, timer in self._active.items():
            if timer.handle is not None:
                remaining = timer.handle.when() - loop_now
                items.append((remaining, {"timer_id": timer_id, "type": "interval", "fire_count": timer.fire_count,
                                          "remaining_seconds": max(0.0, remaining)}))
        items.sort(key=lambda item: (item[0], item[1]["timer_id"]))
        return _timer_page([entry for _, entry in items], self._session_id, self._list_cursor_key, cursor)

    def close(self) -> None:
        self._closed = True
        for timer in self._active.values():
            if timer.handle is not None:
                timer.handle.cancel()
        self._active.clear()
