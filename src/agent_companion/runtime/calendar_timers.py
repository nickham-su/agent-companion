"""飞书进程级日历定时服务；数据库先认领，随后只尝试一次内部投递。"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
from sqlite3 import OperationalError
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfoNotFoundError

from ..calendar_schedule import CalendarError, CalendarRule, CalendarZone, parse_schedule
from ..protocol import AsyncToolResult, ChannelUser, Message, MessageDelivery, ToolSpec
from ..storage._calendar_timers import CalendarTimerRow, CalendarTimerScheduleRow, CalendarTimerStore, instant_key
from ..storage.sqlite import is_sqlite_lock_error
from .sqlite_access import SQLiteAccess
from .tools import Tool, ToolContext


_LOG = logging.getLogger(__name__)
SET_CALENDAR_TIMER_TOOL_NAME = "set_calendar_timer"
_ID_PREFIX = "ct-"
_LIST_TIMES_PREVIEW_LIMIT = 48
_CLOCK_RECHECK_SECONDS = 30.0
_SET_CALENDAR_TIMER = ToolSpec(
    SET_CALENDAR_TIMER_TOOL_NAME,
    "登记落库的日历定时器，返回 timer_id 与下次触发时间；到期唤醒本会话，停机不补发。"
    "重复模式的每个选中日期都使用整套 times；可用 cancel_timer 取消。",
    {
        "type": "object",
        "properties": {
            "frequency": {"type": "string", "enum": ["once", "daily", "weekly", "monthly"]},
            "at": {"type": "string", "description": "仅 once 必填：将来的 YYYY-MM-DDTHH:MM（可带秒、偏移或 Z）；"
                                                    "有偏移时不传 timezone。当地时间不唯一或不存在时请明确偏移。"},
            "times": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True,
                      "description": "仅 daily、weekly、monthly 必填：24 小时制 HH:MM 数组。"},
            "weekdays": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7},
                         "minItems": 1, "uniqueItems": True, "description": "仅 weekly 必填，1=周一、7=周日。"},
            "month_days": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 31},
                           "minItems": 1, "uniqueItems": True, "description": "仅 monthly 必填，当月不存在的日期跳过。"},
            "timezone": {"type": "string", "description": "可选 IANA 时区（如 Asia/Shanghai）；省略使用服务本机时区。"},
            "message": {"type": "string", "description": "可选，到期时传给模型的内容。"},
        },
        "required": ["frequency"],
        "additionalProperties": False,
    },
)

_Submit = Callable[[MessageDelivery], bool]
_PrepareDelivery = Callable[[CalendarTimerRow], Awaitable[_Submit | None]]


@dataclass(frozen=True, slots=True)
class _Plan:
    planned: datetime
    rule: CalendarRule
    zone: CalendarZone
    scheduled_at: str
    matches_rule: bool

    @classmethod
    def load(cls, row: CalendarTimerRow | CalendarTimerScheduleRow) -> "_Plan":
        if not isinstance(row.next_fire_at, str):
            raise CalendarError("invalid_next_fire_at")
        planned = datetime.fromisoformat(row.next_fire_at)
        if planned.tzinfo is None or instant_key(planned) != row.next_fire_at:
            raise CalendarError("invalid_next_fire_at")
        rule = CalendarRule.decode(row.rule)
        if rule.at is not None and rule.at != planned:
            raise CalendarError("invalid_next_fire_at")
        zone = CalendarZone.restore(row.zone_name, row.zone_data)
        return cls(planned, rule, zone, planned.astimezone(zone.tz).isoformat(), rule.matches(planned, zone.tz))


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _delivery(row: CalendarTimerRow, planned_at: str, *, completed: bool) -> MessageDelivery:
    count = row.fire_count + 1
    description = ("单次日历定时器已到期，不再触发。" if completed
                   else f"日历定时器已到期（第 {count} 次），还会继续触发。")
    payload = {"timer_id": row.timer_id, "timer_type": "calendar", "scheduled_at": planned_at,
               "status": "completed" if completed else "active", "fire_count": count, "description": description}
    if row.message is not None:
        payload["message"] = row.message
    text = f"{description}\n{row.message}" if row.message else description
    return MessageDelivery(Message("async_tool_result", async_result=AsyncToolResult("timer_fired", payload, text=text)),
                           "trigger")


class CalendarTimers:
    def __init__(self, store: CalendarTimerStore, *, clock: Callable[[], datetime] = _utc_now) -> None:
        self._store = store
        self._clock = clock
        self._wake = asyncio.Event()
        self._stopped = False
        self._sqlite = SQLiteAccess(retry_locks=True, stopped=lambda: self._stopped)

    def stop(self) -> None:
        self._stopped = True
        self._wake.set()

    def tool(self, session_id: str, user: ChannelUser) -> Tool:
        async def set_timer(args: dict, context: ToolContext) -> str:
            if context.session_id != session_id:
                return '{"error":"not_parent_session"}'
            try:
                rule, zone, message = parse_schedule(args)
                timer_id = _ID_PREFIX + uuid4().hex

                def create() -> str:
                    # 锁重试后重新检查未来时间，且返回成功前必须完成提交。
                    next_at = rule.next_after(self._clock(), zone.tz)
                    if next_at is None:
                        raise CalendarError("time_not_future")
                    displayed = next_at.astimezone(zone.tz).isoformat()
                    self._store.create(CalendarTimerRow(timer_id, session_id, user.key, rule.encode(), zone.name,
                                                        zone.data, message, instant_key(next_at)))
                    return displayed

                next_at = await self._sqlite(create)
            except CalendarError as exc:
                return json.dumps({"error": str(exc)})
            except OverflowError:
                return '{"error":"invalid_arguments"}'
            self._wake.set()
            return json.dumps({"status": "accepted", "timer_id": timer_id, "next_fire_at": next_at})

        return Tool(_SET_CALENDAR_TIMER, set_timer, reject_duplicate_keys=True)

    async def list_active(self, session_id: str) -> list[tuple[datetime, dict[str, Any]]]:
        entries = []
        for row in await self._sqlite(self._store.active_for_session, session_id):
            # 日历 ID 是 UUID 组成的短文本；异常超长的持久化 ID 不能阻断整页。
            if (not isinstance(row.timer_id, str) or not 1 <= len(row.timer_id) <= 128
                    or type(row.fire_count) is not int or row.fire_count < 0):
                continue
            try:
                plan = _Plan.load(row)
            except (ValueError, OverflowError, ZoneInfoNotFoundError):
                # 查询只跳过不可解读的计划，留给调度器处理原记录。
                continue
            if not plan.matches_rule:
                continue
            rule = plan.rule
            schedule: dict[str, Any] = {"frequency": rule.frequency}
            if rule.at is not None:
                schedule["at"] = rule.at.isoformat()
            else:
                times = [clock.isoformat(timespec="minutes") for clock in rule.times[:_LIST_TIMES_PREVIEW_LIMIT]]
                if len(rule.times) > _LIST_TIMES_PREVIEW_LIMIT:
                    schedule["times_preview"] = times
                    schedule["times_total"] = len(rule.times)
                else:
                    schedule["times"] = times
                if rule.frequency == "weekly":
                    schedule["weekdays"] = rule.days
                elif rule.frequency == "monthly":
                    schedule["month_days"] = rule.days
                if plan.zone.name != "local" or plan.zone.data is None:
                    schedule["timezone"] = plan.zone.name
            entries.append((plan.planned, {"timer_id": row.timer_id, "type": "calendar", "fire_count": row.fire_count,
                                          "schedule": schedule, "next_fire_at": plan.scheduled_at}))
        return entries

    async def cancel(self, session_id: str, timer_id: str) -> bool:
        if not timer_id.startswith(_ID_PREFIX):
            return False
        changed = await self._sqlite(self._store.cancel, session_id, timer_id)
        if changed:
            self._wake.set()
        return changed

    def _fail(self, row: CalendarTimerRow, error: Exception) -> None:
        if self._store.advance(row, next_fire_at=None, status="failed", increment=False):
            _LOG.warning("calendar timer schedule unavailable; error_type=%s", type(error).__name__)

    async def _process(self, row: CalendarTimerRow, plan: _Plan, prepare: _PrepareDelivery,
                       *, recovery_cutoff: datetime | None) -> None:
        submit = None
        deliver = plan.matches_rule and recovery_cutoff is None
        if deliver:
            try:
                # 只准备路由，不投递。这样最终的数据库认领到同步提交之间没有 await；
                # 初始化期间取消成功的规则不会多触发一次。
                submit = await prepare(row)
            except Exception as exc:
                _LOG.warning("calendar timer route unavailable; error_type=%s", type(exc).__name__)
        if self._stopped:
            return

        def advance() -> str | None:
            cutoff = recovery_cutoff if recovery_cutoff is not None else self._clock()
            if plan.matches_rule and plan.planned > cutoff:  # 合法时点可能因时钟回拨尚未到期。
                return None
            try:
                next_at = plan.rule.next_after(cutoff, plan.zone.tz)
                if not plan.matches_rule and next_at == plan.planned:
                    raise CalendarError("invalid_next_fire_at")
            except (ValueError, OverflowError) as exc:
                self._fail(row, exc)
                return None
            status = "active" if next_at is not None else ("expired" if recovery_cutoff is not None else "completed")
            if self._store.advance(row, next_fire_at=next_at, status=status, increment=deliver):
                return status
            return None

        status = await self._sqlite(advance)
        if status is None or not deliver:
            return
        try:
            if submit is None or not submit(_delivery(row, plan.scheduled_at, completed=status == "completed")):
                _LOG.warning("calendar timer event not accepted")
        except Exception as exc:
            _LOG.warning("calendar timer event submission failed; error_type=%s", type(exc).__name__)

    async def run(self, prepare: _PrepareDelivery) -> None:
        recovery_cutoff = self._clock()
        while not self._stopped:
            self._wake.clear()
            try:
                row = await self._sqlite(self._store.first_active)
                if row is None:
                    recovery_cutoff = None
                    delay = _CLOCK_RECHECK_SECONDS
                else:
                    try:
                        plan = _Plan.load(row)
                    except (ValueError, OverflowError, ZoneInfoNotFoundError) as exc:
                        await self._sqlite(self._fail, row, exc)
                        await asyncio.sleep(0)
                        continue
                    if plan.matches_rule and recovery_cutoff is not None and plan.planned >= recovery_cutoff:
                        # 只相信规范、有效的排序键；坏记录不能提前结束重启恢复。
                        recovery_cutoff = None
                    now = self._clock()
                    if not plan.matches_rule or recovery_cutoff is not None or plan.planned <= now:
                        await self._process(row, plan, prepare, recovery_cutoff=recovery_cutoff)
                        await asyncio.sleep(0)
                        continue
                    delay = min((plan.planned - now).total_seconds(), _CLOCK_RECHECK_SECONDS)
            except OperationalError as exc:
                if not is_sqlite_lock_error(exc):
                    raise
                _LOG.warning("calendar timer storage busy; rescheduling")
                delay = 1.0
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except TimeoutError:
                pass
