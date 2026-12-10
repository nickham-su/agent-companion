import asyncio
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import datetime
from functools import partial
import json
from pathlib import Path
from sqlite3 import OperationalError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_companion.app import private_feishu_identity, run_feishu, running_agent
from agent_companion.channels.feishu.channel import FeishuPoller, private_session_id
from agent_companion.channels.feishu.cli import CommandResult, FeishuDiscovery
from agent_companion.config import FeishuSettings, Settings
from agent_companion.protocol import ChannelUser, ToolCall
from agent_companion.runtime.calendar_timers import SET_CALENDAR_TIMER_TOOL_NAME, CalendarTimers
from agent_companion.runtime.subtasks import AgentRole
from agent_companion.runtime.timers import CANCEL_TIMER_TOOL_NAME, LIST_TIMERS_TOOL_NAME, SET_TIMER_TOOL_NAME, Timers
from agent_companion.runtime.tools import ToolContext, Tools
from agent_companion.storage.sqlite import History
from test_calendar_schedule import _TZIF_V2_NO_FOOTER


_USER = ChannelUser("ou_synthetic_timer_user")
_OTHER = ChannelUser("ou_synthetic_timer_other")
_ACCOUNT = ChannelUser("ou_synthetic_timer_account")
_SESSION = private_session_id(_USER)
_SET = SET_CALENDAR_TIMER_TOOL_NAME
_CANCEL = CANCEL_TIMER_TOOL_NAME
_LIST = LIST_TIMERS_TOOL_NAME
_DAILY = {"frequency": "daily", "timezone": "UTC", "times": ["09:00"]}


class _Clock:
    def __init__(self, value):
        self.set(value)

    def __call__(self):
        return self.value

    def set(self, value, service=None):
        self.value = datetime.fromisoformat(value)
        if service is not None:
            service._wake.set()  # 模拟时钟到期，无需等待实际时间。


async def _call(tools, name, args, session_id=_SESSION):
    return json.loads(await _call_raw(tools, name, args, session_id))


async def _call_raw(tools, name, args, session_id):
    request = ToolCall("call", name, args if isinstance(args, str) else json.dumps(args))
    return await tools.execute(request, ToolContext(session_id, "run", request.id))


def _tools(service, user=_USER):
    session_id = private_session_id(user)

    async def cancel(timer_id):
        return await service.cancel(session_id, timer_id)

    interval = Timers(session_id, lambda _: True, cancel_calendar=cancel,
                      list_calendar=partial(service.list_active, session_id))
    return Tools((service.tool(session_id, user), *interval.tools)), interval


def _state(history, timer_id):
    return tuple(history._db.execute("SELECT status, next_fire_at, fire_count FROM calendar_timers WHERE timer_id = ?",
                                     (timer_id,)).fetchone())


async def _until(predicate):
    for _ in range(500):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("calendar timer condition did not become true")


@asynccontextmanager
async def _running(service, prepare):
    task = asyncio.create_task(service.run(prepare))
    try:
        yield
    finally:
        service.stop()
        await asyncio.wait_for(task, timeout=1)


class CalendarTimersTest(unittest.IsolatedAsyncioTestCase):
    async def _collect_pages(self, tools, *, max_pages):
        args = {}
        entries = []
        used_cursors = []
        for _ in range(max_pages):
            raw = await _call_raw(tools, _LIST, args, _SESSION)
            self.assertLessEqual(len(raw.encode("utf-8")), 7 * 1024)
            page = json.loads(raw)  # 公共工具层截断会破坏 JSON，不能靠归档继续。
            entries.extend(page["timers"])
            if "next_cursor" not in page:
                return entries, used_cursors
            self.assertTrue(page["timers"])
            cursor = page["next_cursor"]
            self.assertNotIn(cursor, used_cursors)
            used_cursors.append(cursor)
            args = {"cursor": cursor}
        self.fail("timer listing did not finish within expected pages")

    async def test_list_paginates_common_plans_with_only_list_permission(self):
        now = _Clock("2027-01-01T08:00Z")
        other_session = private_session_id(_OTHER)
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            history.ensure_main_agent(other_session)
            service = CalendarTimers(history.calendar_timers, clock=now)
            setup, _ = _tools(service)
            other_setup, _ = _tools(service, _OTHER)
            other_timer = await _call(other_setup, _SET, _DAILY, other_session)
            expected = []
            for minute in reversed(range(35)):
                east = minute % 2 != 0
                begin = 17 if east else 9
                result = await _call(setup, _SET, {"frequency": "weekly", "weekdays": [1, 2, 3, 4, 5],
                                                  "timezone": "Asia/Shanghai" if east else "UTC",
                                                  "times": [f"{hour:02d}:{minute:02d}" for hour in range(begin, begin + 7)]})
                self.assertEqual(result["status"], "accepted")
                expected.append((datetime.fromisoformat(result["next_fire_at"]), result["timer_id"]))
            roles = {"main": AgentRole(None, (_LIST,))}
            async with running_agent(Settings(), history, object(), object(), session_id=_SESSION, user=_USER,
                                     roles=roles, calendar_timers=service) as (runtime, _):
                tools = runtime._tools
                self.assertEqual([tool.name for tool in tools.specs], [_LIST])
                entries, cursors = await self._collect_pages(tools, max_pages=4)
                self.assertTrue(cursors)
                unpaged_bytes = json.dumps({"timers": entries}, separators=(",", ":")).encode("utf-8")
                self.assertGreater(len(unpaged_bytes), 8 * 1024)
                self.assertTrue(all(len(entry["schedule"]["times"]) == 7 for entry in entries))
                self.assertEqual([entry["timer_id"] for entry in entries], [timer_id for _, timer_id in sorted(expected)])
                self.assertNotIn(other_timer["timer_id"], {entry["timer_id"] for entry in entries})

                original_cursor = cursors[0]
                offset, signature = original_cursor.split(".")
                forged_cursor = f"{int(offset) - 1}.{signature}"
                self.assertEqual(await _call(tools, _LIST, {"cursor": forged_cursor}), {"error": "stale_cursor"})
                async with running_agent(Settings(), history, object(), object(), session_id=other_session, user=_OTHER,
                                         roles=roles, calendar_timers=service) as (other_runtime, _):
                    other_result = await _call(other_runtime._tools, _LIST, {"cursor": original_cursor}, other_session)
                    self.assertEqual(other_result, {"error": "stale_cursor"})

                # 合法推进同一规则，使第一条移到末尾；ID 集合不变也须作废旧游标。
                _, moved = min(expected)
                with history._db:
                    history._db.execute("UPDATE calendar_timers SET next_fire_at = ? WHERE timer_id = ?",
                                        ("2027-01-01T10:00:00.000000+00:00", moved))
                self.assertEqual(await _call(tools, _LIST, {"cursor": original_cursor}), {"error": "stale_cursor"})
                expected = sorted((datetime.fromisoformat("2027-01-01T10:00Z") if timer_id == moved else planned,
                                   timer_id) for planned, timer_id in expected)
                refreshed, cursors = await self._collect_pages(tools, max_pages=4)
                self.assertEqual([entry["timer_id"] for entry in refreshed], [timer_id for _, timer_id in expected])
                self.assertTrue(await service.cancel(_SESSION, moved))
                self.assertEqual(await _call(tools, _LIST, {"cursor": cursors[0]}), {"error": "stale_cursor"})
                after_cancel, _ = await self._collect_pages(tools, max_pages=4)
                self.assertEqual([entry["timer_id"] for entry in after_cancel], [timer_id for _, timer_id in expected[:-1]])

    async def test_list_keeps_id_of_single_plan_with_all_minutes(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            tools, _ = _tools(CalendarTimers(history.calendar_timers, clock=now))
            times = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in range(60)]
            result = await _call(tools, _SET, dict(_DAILY, times=times))
            entries, cursors = await self._collect_pages(tools, max_pages=1)
            self.assertEqual(cursors, [])
            self.assertEqual(entries, [{"timer_id": result["timer_id"], "type": "calendar", "fire_count": 0,
                                        "next_fire_at": result["next_fire_at"],
                                        "schedule": {"frequency": "daily", "timezone": "UTC",
                                                     "times_preview": times[:48], "times_total": 1440}}])

    async def test_list_counts_unicode_bytes_and_keeps_oversized_rule_as_summary(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            tools, _ = _tools(CalendarTimers(history.calendar_timers, clock=now))
            base = await _call(tools, _SET, _DAILY)
            original = history.calendar_timers.first_active()
            zone_data = _TZIF_V2_NO_FOOTER + b"\nUTC0\n"
            for timer_id, count in (("ct-long-a", 1250), ("ct-long-b", 1250), ("ct-long-c", 3000)):
                history.calendar_timers.create(replace(original, timer_id=timer_id, zone_name="东" * count,
                                                       zone_data=zone_data))
            entries, cursors = await self._collect_pages(tools, max_pages=3)
            self.assertTrue(cursors)
            by_id = {entry["timer_id"]: entry for entry in entries}
            self.assertEqual(set(by_id), {base["timer_id"], "ct-long-a", "ct-long-b", "ct-long-c"})
            self.assertEqual(by_id["ct-long-a"]["schedule"]["timezone"], "东" * 1250)
            self.assertEqual(by_id["ct-long-b"]["schedule"]["timezone"], "东" * 1250)
            self.assertEqual(by_id["ct-long-c"], {"timer_id": "ct-long-c", "type": "calendar", "fire_count": 0,
                                                "next_fire_at": base["next_fire_at"],
                                                "schedule_preview": {"frequency": "daily"}})

    async def test_list_merges_real_instants_with_stable_ties_and_close_deadlines(self):
        class IntervalClock:
            def time(self):
                return 100.0

            def call_later(self, delay, callback, *args):
                return asyncio.TimerHandle(self.time() + delay, callback, args, asyncio.get_running_loop())

        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            service = CalendarTimers(history.calendar_timers, clock=now)
            tools, interval = _tools(service)
            self.addCleanup(interval.close)
            interval._loop = IntervalClock()

            async def once(at):
                result = await _call(tools, _SET, {"frequency": "once", "at": at, "message": "synthetic note"})
                return result["timer_id"]

            overdue = await once("2027-01-01T16:59:29+08:00")
            early = await once("2027-01-01T16:59:59+08:00")
            tie_west = await once("2027-01-01T04:00-05:00")
            tie_east = await once("2027-01-01T17:00+08:00")
            exact = (await _call(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30}))["timer_id"]
            near = (await _call(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30.0000005}))["timer_id"]

            with patch("agent_companion.runtime.timers.datetime") as wall_clock:
                wall_clock.now.return_value = datetime.fromisoformat("2027-01-01T08:59:30Z")
                result = (await _call(tools, _LIST, {}))["timers"]
                wall_clock.now.assert_called_once()
            self.assertEqual([item["timer_id"] for item in result],
                             [overdue, early, *sorted((tie_west, tie_east, exact)), near])
            self.assertEqual(result[1], {"timer_id": early, "type": "calendar", "fire_count": 0,
                                         "schedule": {"frequency": "once", "at": "2027-01-01T08:59:59+00:00"},
                                         "next_fire_at": "2027-01-01T16:59:59+08:00"})
            self.assertAlmostEqual(result[-1]["remaining_seconds"], 30.0000005, places=10)

    async def test_list_projected_rules_skip_inactive_and_broken_rows_without_writes(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            tools, _ = _tools(CalendarTimers(history.calendar_timers, clock=now))
            weekly = (await _call(tools, _SET, {"frequency": "weekly", "weekdays": [5, 1],
                                               "timezone": "UTC", "times": ["15:00", "09:00"]}))["timer_id"]
            monthly = (await _call(tools, _SET, {"frequency": "monthly", "month_days": [15, 1],
                                                "timezone": "Asia/Shanghai", "times": ["17:00"]}))["timer_id"]
            original = history.calendar_timers.first_active()
            for timer_id, fields in (("ct-bad-rule", {"rule": "{}"}),
                                     ("ct-bad-zone", {"zone_data": _TZIF_V2_NO_FOOTER}),
                                     ("ct-bad-count", {}),
                                     ("ct-bad-schedule", {"next_fire_at": "2027-01-01T09:01:00.000000+00:00"}),
                                     ("ct-bad-date", {"next_fire_at": "!!!"})):
                history.calendar_timers.create(replace(original, timer_id=timer_id, **fields))
            with history._db:
                history._db.execute("UPDATE calendar_timers SET fire_count = 2 WHERE timer_id = ?", (weekly,))
                history._db.execute("UPDATE calendar_timers SET fire_count = 'bad' WHERE timer_id = 'ct-bad-count'")
            cancelled = (await _call(tools, _SET, _DAILY))["timer_id"]
            await _call(tools, _CANCEL, {"timer_id": cancelled})
            for status in ("completed", "expired", "failed"):
                row = replace(original, timer_id=f"ct-{status}")
                history.calendar_timers.create(row)
                self.assertTrue(history.calendar_timers.advance(row, next_fire_at=None, status=status,
                                                               increment=status == "completed"))

            changes = history._db.total_changes
            entries = {row["timer_id"]: row for row in (await _call(tools, _LIST, {}))["timers"]}
            self.assertEqual(history._db.total_changes, changes)
            self.assertEqual(entries, {
                weekly: {"timer_id": weekly, "type": "calendar", "fire_count": 2, "next_fire_at": "2027-01-01T09:00:00+00:00",
                         "schedule": {"frequency": "weekly", "weekdays": [1, 5], "times": ["09:00", "15:00"],
                                      "timezone": "UTC"}},
                monthly: {"timer_id": monthly, "type": "calendar", "fire_count": 0, "next_fire_at": "2027-01-01T17:00:00+08:00",
                          "schedule": {"frequency": "monthly", "month_days": [1, 15], "times": ["17:00"],
                                       "timezone": "Asia/Shanghai"}},
            })

    async def test_list_only_role_sees_own_persisted_plans_even_after_reopening(self):
        now = _Clock("2027-01-01T08:00Z")
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            settings = Settings(database=Path(directory, "timers.sqlite3"), workspace_root=Path(directory, "workspaces"))
            with closing(History(settings.database)) as history:
                service = CalendarTimers(history.calendar_timers, clock=now)
                history.ensure_main_agent(private_session_id(_OTHER))
                other_tools, _ = _tools(service, _OTHER)
                other = await _call(other_tools, _SET, _DAILY, session_id=private_session_id(_OTHER))
                self.assertEqual(other["status"], "accepted")
                roles = {"main": AgentRole(None, (SET_TIMER_TOOL_NAME, _SET, _LIST))}
                async with running_agent(settings, history, object(), object(), session_id=_SESSION, user=_USER,
                                         roles=roles, calendar_timers=service) as (runtime, _):
                    owned = await _call(runtime._tools, _SET, _DAILY)
                    interval = await _call(runtime._tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
                    before = (await _call(runtime._tools, _LIST, {}))["timers"]
                    self.assertEqual({row["timer_id"] for row in before}, {owned["timer_id"], interval["timer_id"]})

            with closing(History(settings.database)) as history:
                roles = {"main": AgentRole(None, (_LIST,))}
                service = CalendarTimers(history.calendar_timers, clock=now)
                async with running_agent(settings, history, object(), object(), session_id=_SESSION, user=_USER,
                                         roles=roles, calendar_timers=service) as (runtime, _):
                    self.assertEqual([spec.name for spec in runtime._tools.specs], [_LIST])
                    rows = (await _call(runtime._tools, _LIST, {}))["timers"]
                    self.assertEqual([row["timer_id"] for row in rows], [owned["timer_id"]])

    async def test_list_scopes_child_and_offline_tools_to_own_interval_timers(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            service = CalendarTimers(history.calendar_timers, clock=now)
            roles = {"main": AgentRole(None, (_SET, _LIST)), "child": AgentRole(None, (_LIST, SET_TIMER_TOOL_NAME)),
                     "observer": AgentRole(None, (_LIST,))}
            async with running_agent(Settings(), history, object(), object(), session_id=_SESSION, user=_USER,
                                     roles=roles, calendar_timers=service) as (runtime, tree):
                parent = await _call(runtime._tools, _SET, _DAILY)
                # 绑定已存在的子会话，无需模型委派或用户输入。
                parent_id = history.ensure_main_agent(_SESSION).agent_id
                with history._db:
                    child = history._insert_agent("child-fixture", "child", parent_id)
                    observer = history._insert_agent("observer-fixture", "observer", parent_id)
                original = history.calendar_timers.first_active()
                history.calendar_timers.create(replace(original, timer_id="ct-child-fixture", session_id=child.session_id))
                child_tools = tree._bind(child).runtime._tools
                observer_tools = tree._bind(observer).runtime._tools
                self.assertEqual([spec.name for spec in observer_tools.specs], [_LIST])
                self.assertEqual(await _call(observer_tools, _LIST, {}, session_id=observer.session_id), {"timers": []})
                interval = await _call(child_tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30}, child.session_id)
                rows = (await _call(child_tools, _LIST, {}, child.session_id))["timers"]
                self.assertEqual([(row["timer_id"], row["type"]) for row in rows], [(interval["timer_id"], "interval")])
                self.assertEqual([row["timer_id"] for row in (await _call(runtime._tools, _LIST, {}))["timers"]],
                                 [parent["timer_id"]])

            async with running_agent(Settings(), history, object(), object(), session_id="offline",
                                     roles={"main": AgentRole(None, (_LIST, SET_TIMER_TOOL_NAME))}) as (runtime, _):
                interval = await _call(runtime._tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30}, "offline")
                rows = (await _call(runtime._tools, _LIST, {}, "offline"))["timers"]
                self.assertEqual([(row["timer_id"], row["type"]) for row in rows], [(interval["timer_id"], "interval")])

    async def test_damaged_sqlite_rows_do_not_interrupt_recovery_or_delivery(self):
        now = _Clock("2027-01-01T01:00Z")
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            database = Path(directory, "calendar.sqlite3")
            with closing(History(database)) as history:
                history.ensure_main_agent(_SESSION)
                service = CalendarTimers(history.calendar_timers, clock=now)
                tools, _ = _tools(service)
                good = (await _call(tools, _SET, _DAILY))["timer_id"]
                template = history.calendar_timers.first_active()
                missed = (await _call(tools, _SET, {"frequency": "once", "at": "2027-01-01T07:00Z"}))["timer_id"]
                variants = {
                    "bad-date": {"next_fire_at": "0000-01-01T06:00:00.000000+00:00"},
                    # 按字符串排在 07:00 前，实际时点却在启动水位之后，不能清除恢复水位。
                    "clock-offset": {"next_fire_at": "2027-01-01T06:00:00.000000-07:00"},
                    "naive": {"next_fire_at": "2027-01-01T06:01:00"},
                    "noncanonical": {"next_fire_at": "2027-01-01T06:02:00Z"},
                    "bad-shape": {"rule": "{}"},
                    "bad-times": {"rule": '{"frequency":"daily","times":[],"days":[]}'},
                    "bad-days": {"rule": '{"frequency":"monthly","times":["09:00"],"days":[32]}'},
                    "unknown-zone": {"zone_name": "Invalid/Calendar_Zone"},
                    "truncated-zone": {"zone_data": b"TZif" + bytes(16)},
                    "truncated-v2-zone": {"zone_data": _TZIF_V2_NO_FOOTER},
                    "invalid-offset": {"zone_name": "+05:60"},
                }
                for suffix, overrides in variants.items():
                    fields = {"next_fire_at": "2027-01-01T06:30:00.000000+00:00", **overrides}
                    history.calendar_timers.create(replace(template, timer_id=f"ct-{suffix}", **fields))

            now.set("2027-01-01T08:00Z")
            with closing(History(database)) as history:
                service = CalendarTimers(history.calendar_timers, clock=now)
                prepared = []
                received = []

                async def prepare(row):
                    prepared.append(row.timer_id)

                    def submit(delivery):
                        received.append(delivery.message.async_result.payload["timer_id"])
                        return True
                    return submit

                with self.assertLogs("agent_companion.runtime.calendar_timers", "WARNING") as logs:
                    async with _running(service, prepare):
                        await _until(lambda: _state(history, missed)[0] == "expired")
                        for suffix in variants:
                            self.assertEqual(_state(history, f"ct-{suffix}"), ("failed", None, 0), suffix)
                        self.assertEqual(prepared, [])
                        now.set("2027-01-01T09:00:01Z", service)
                        await _until(lambda: received == [good])
                        self.assertEqual(prepared, [good])
                        self.assertEqual(_state(history, good), ("active", "2027-01-02T09:00:00.000000+00:00", 1))
                self.assertEqual(len(logs.output), len(variants))

    async def test_repeating_timer_repairs_mismatched_time_during_recovery_and_live(self):
        for recovering in (True, False):
            with self.subTest(recovering=recovering), closing(History(":memory:")) as history:
                history.ensure_main_agent(_SESSION)
                now = _Clock("2027-01-01T07:00Z")
                service = CalendarTimers(history.calendar_timers, clock=now)
                tools, _ = _tools(service)
                received = []

                async def install_mismatched():
                    result = await _call(tools, _SET, _DAILY)
                    with history._db:
                        history._db.execute("UPDATE calendar_timers SET next_fire_at = ? WHERE timer_id = ?",
                                            ("2027-01-01T08:00:00.000000+00:00", result["timer_id"]))
                    return result["timer_id"]

                async def prepare(row):
                    def submit(delivery):
                        received.append((row.timer_id, delivery.message.async_result.payload["scheduled_at"]))
                        return True
                    return submit

                if recovering:
                    timer_id = await install_mismatched()
                first_active = history.calendar_timers.first_active

                def read():
                    # 恢复水位是 07:00，读库时已过真正的 09:00。若被 08:00 错误清除水位，就会跳过今天。
                    if recovering:
                        now.set("2027-01-01T09:01Z")
                    return first_active()

                with patch.object(history.calendar_timers, "first_active", side_effect=read):
                    async with _running(service, prepare):
                        if not recovering:
                            await asyncio.sleep(0)  # 空库完成恢复，之后按实时 now 修复。
                            now.set("2027-01-01T08:01Z")
                            timer_id = await install_mismatched()
                            await _until(lambda: _state(history, timer_id) == ("active", "2027-01-01T09:00:00.000000+00:00", 0))
                            now.set("2027-01-01T09:01Z", service)
                        await _until(lambda: received == [(timer_id, "2027-01-01T09:00:00+00:00")])
                        self.assertEqual(_state(history, timer_id), ("active", "2027-01-02T09:00:00.000000+00:00", 1))

    async def test_calendar_calculation_failure_is_isolated_but_storage_errors_propagate(self):
        now = _Clock("9999-12-31T23:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            service = CalendarTimers(history.calendar_timers, clock=now)
            tools, _ = _tools(service)
            bad = (await _call(tools, _SET, dict(_DAILY, times=["23:30"])))["timer_id"]
            good = (await _call(tools, _SET, {"frequency": "once", "at": "9999-12-31T23:59Z"}))["timer_id"]
            received = []

            async def prepare(row):
                def submit(_):
                    received.append(row.timer_id)
                    return True
                return submit

            with self.assertLogs("agent_companion.runtime.calendar_timers", "WARNING"):
                async with _running(service, prepare):
                    await asyncio.sleep(0)
                    now.set("9999-12-31T23:59Z", service)
                    await _until(lambda: received == [good])
                    self.assertEqual(_state(history, bad), ("failed", None, 0))
            service = CalendarTimers(history.calendar_timers, clock=now)
            with patch.object(history.calendar_timers, "first_active", side_effect=OperationalError("synthetic failure")):
                with self.assertRaisesRegex(OperationalError, "synthetic failure"):
                    await service.run(prepare)

    async def test_message_rejects_unpaired_surrogates_and_accepts_unicode(self):
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            service = CalendarTimers(history.calendar_timers, clock=_Clock("2027-01-01T08:00Z"))
            tools, _ = _tools(service)
            for message in ("\ud800", "before\udfffafter"):
                self.assertEqual(await _call(tools, _SET, dict(_DAILY, message=message)),
                                 {"error": "invalid_arguments"})
            self.assertIsNone(history.calendar_timers.first_active())
            self.assertEqual((await _call(tools, _SET, dict(_DAILY, message="提醒 🌙")))["status"], "accepted")
            self.assertEqual(history.calendar_timers.first_active().message, "提醒 🌙")

    async def test_file_reopen_skips_missed_and_restores_future_rules(self):
        now = _Clock("2027-01-01T08:00Z")
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            database = Path(directory, "timers.sqlite3")
            with closing(History(database)) as history:
                self.assertEqual(history._db.execute("PRAGMA user_version").fetchone()[0], 6)
                # 模拟旧 v6 文件缺少附表。重开应补建，不更改已有数据。
                history._db.execute("DROP TABLE calendar_timers")
                original_agent = history.ensure_main_agent(_SESSION)
            with closing(History(database)) as history:
                self.assertEqual(history.ensure_main_agent(_SESSION), original_agent)
                service = CalendarTimers(history.calendar_timers, clock=now)
                tools, _ = _tools(service)
                missed = (await _call(tools, _SET, {"frequency": "once", "at": "2027-01-01T09:00Z"}))["timer_id"]
                future = (await _call(tools, _SET, {"frequency": "once", "at": "2027-01-02T11:00+01:00"}))["timer_id"]
                repeat = (await _call(tools, _SET, dict(_DAILY, message="synthetic reminder")))["timer_id"]
            now.set("2027-01-02T08:00Z")
            with closing(History(database)) as history:
                service = CalendarTimers(history.calendar_timers, clock=now)
                received = []

                async def prepare(row):
                    def submit(delivery):
                        payload = delivery.message.async_result.payload
                        # 已提交推进，之后才尝试投递。
                        self.assertEqual(_state(history, row.timer_id)[::2], (payload["status"], payload["fire_count"]))
                        self.assertEqual(delivery.intent, "trigger")
                        self.assertEqual(delivery.message.async_result.kind, "timer_fired")
                        received.append(payload)
                        return True
                    return submit

                async with _running(service, prepare):
                    await _until(lambda: _state(history, repeat)[1].startswith("2027-01-02")
                                 and _state(history, missed)[0] == "expired")
                    self.assertEqual(_state(history, missed), ("expired", None, 0))
                    self.assertEqual(_state(history, future), ("active", "2027-01-02T10:00:00.000000+00:00", 0))
                    self.assertEqual(received, [])
                    now.set("2027-01-02T09:00:01Z", service)
                    await _until(lambda: len(received) == 1)
                    self.assertEqual(received[0]["scheduled_at"], "2027-01-02T09:00:00+00:00")
                    self.assertEqual(received[0]["message"], "synthetic reminder")
                    self.assertNotIn("max_fires", received[0])
                    self.assertEqual(_state(history, repeat), ("active", "2027-01-03T09:00:00.000000+00:00", 1))
                    now.set("2027-01-02T10:01Z", service)
                    await _until(lambda: len(received) == 2)
                    self.assertEqual(received[1]["scheduled_at"], "2027-01-02T11:00:00+01:00")
                    self.assertEqual(_state(history, future), ("completed", None, 1))
                # 重开后不会重投已完成的绝对时点。
            with closing(History(database)) as history:
                self.assertEqual(history.calendar_timers.first_active().timer_id, repeat)
                self.assertEqual(_state(history, future), ("completed", None, 1))

    async def test_cancellation_session_isolation_and_stale_claim(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            other_session = private_session_id(_OTHER)
            history.ensure_main_agent(other_session)
            service = CalendarTimers(history.calendar_timers, clock=now)
            tools, timer = _tools(service)
            other_tools, _ = _tools(service, _OTHER)
            created = await _call(tools, _SET, _DAILY)
            timer_id = created["timer_id"]
            self.assertEqual(created["next_fire_at"], "2027-01-01T09:00:00+00:00")
            self.assertEqual(await _call(other_tools, _CANCEL, {"timer_id": timer_id}, other_session),
                             {"status": "not_active"})
            self.assertEqual(await _call(tools, _SET, _DAILY, other_session), {"error": "not_parent_session"})
            self.assertEqual(await _call(tools, _SET, {"frequency": "once", "at": "2027-01-01T08:00Z"}),
                             {"error": "time_not_future"})
            self.assertEqual(await _call(tools, _SET, '{"frequency":"daily","times":["09:00"],"times":["10:00"]}'),
                             {"error": "invalid_arguments"})
            interval = await _call(tools, SET_TIMER_TOOL_NAME, {"interval_seconds": 30})
            self.addCleanup(timer.close)
            self.assertEqual(await _call(tools, _CANCEL, {"timer_id": interval["timer_id"]}), {"status": "cancelled"})
            row = history.calendar_timers.first_active()
            prepared = asyncio.Event()
            release = asyncio.Event()
            advanced = asyncio.Event()
            submitted = []

            async def prepare(_):
                prepared.set()
                await release.wait()
                return submitted.append

            advance_original = history.calendar_timers.advance

            def advance(*args, **kwargs):
                result = advance_original(*args, **kwargs)
                advanced.set()
                return result

            with patch.object(history.calendar_timers, "advance", side_effect=advance):
                async with _running(service, prepare):
                    try:
                        await asyncio.sleep(0)
                        now.set("2027-01-01T09:00:00.001Z", service)
                        await asyncio.wait_for(prepared.wait(), 1)
                        self.assertEqual(await _call(tools, _CANCEL, {"timer_id": timer_id}), {"status": "cancelled"})
                    finally:
                        release.set()
                    await asyncio.wait_for(advanced.wait(), 1)
            self.assertEqual(submitted, [])
            self.assertEqual(_state(history, timer_id), ("cancelled", None, 0))
            self.assertFalse(history.calendar_timers.advance(row, next_fire_at=None, status="completed", increment=True))

    async def test_failed_delivery_skips_backlog_and_retains_next_occurrence(self):
        now = _Clock("2027-01-01T08:00Z")
        with closing(History(":memory:")) as history:
            history.ensure_main_agent(_SESSION)
            service = CalendarTimers(history.calendar_timers, clock=now)
            tools, _ = _tools(service)
            timer_id = (await _call(tools, _SET, _DAILY))["timer_id"]
            attempts = []

            async def prepare(_):
                def submit(delivery):
                    attempts.append(delivery.message.async_result.payload["scheduled_at"])
                    return len(attempts) > 1
                return submit

            async with _running(service, prepare):
                await asyncio.sleep(0)
                with self.assertLogs("agent_companion.runtime.calendar_timers", "WARNING"):
                    now.set("2027-01-03T10:00Z", service)
                    await _until(lambda: len(attempts) == 1)
                self.assertEqual(_state(history, timer_id), ("active", "2027-01-04T09:00:00.000000+00:00", 1))
                now.set("2027-01-04T09:00:01Z", service)
                await _until(lambda: len(attempts) == 2)
            self.assertEqual(attempts, ["2027-01-01T09:00:00+00:00", "2027-01-04T09:00:00+00:00"])

    async def test_feishu_recreates_correct_route_and_wakes_real_runtime_without_user_input(self):
        now = _Clock("2027-01-01T08:00Z")
        seen = asyncio.Future()
        poller_ready = asyncio.Event()
        service_instances = []

        class Model:
            async def stream(self, messages, tools, **_):
                if not seen.done():
                    seen.set_result((messages, tools))
                for event in ():  # 验证唤醒不需要渠道回复或模型 I/O。
                    yield event

        async def fake_cli(argv, data, timeout):
            if argv[1:4] != ("api", "GET", "/open-apis/authen/v1/user_info"):
                raise AssertionError("unexpected CLI call")
            return CommandResult(0, json.dumps({"ok": True, "identity": "user",
                                                 "data": {"open_id": _ACCOUNT.key}}).encode(), b"")

        async def poller(_):
            poller_ready.set()
            await asyncio.Future()  # 不提供任何用户文字或来电。

        def open_service(store):
            service = CalendarTimers(store, clock=now)
            service_instances.append(service)
            return service

        with TemporaryDirectory(dir=Path.cwd()) as directory:
            settings = Settings(database=Path(directory, "feishu.sqlite3"), workspace_root=Path(directory, "workspaces"),
                                feishu=FeishuSettings(cli="mock-cli"))
            with closing(History(settings.database)) as history:
                history.bind_feishu_private(private_feishu_identity(_ACCOUNT), started_ms=1)
                history.ensure_main_agent(_SESSION)
                service = CalendarTimers(history.calendar_timers, clock=now)
                tools, _ = _tools(service)
                result = await _call(tools, _SET, {"frequency": "once", "at": "2027-01-01T09:00Z", "message": "fixture"})
                valid = history.calendar_timers.first_active()
                history.calendar_timers.create(replace(
                    valid, timer_id="ct-invalid-route", peer_open_id=_OTHER.key,
                    rule=json.dumps({"frequency": "once", "at": "2027-01-01T08:59:00+00:00"}),
                    next_fire_at="2027-01-01T08:59:00.000000+00:00"))
            discovery = FeishuDiscovery("mock-cli", timeout=1, runner=fake_cli)
            roles = {"main": AgentRole(None, (_SET, _CANCEL))}
            with (closing(History(settings.database)) as history,
                  patch.object(FeishuPoller, "run", poller),
                  patch("agent_companion.app.CalendarTimers", side_effect=open_service)):
                task = asyncio.create_task(run_feishu(settings, history, Model(), object(), roles=roles, discovery=discovery))
                try:
                    await asyncio.wait_for(poller_ready.wait(), 1)
                    await asyncio.sleep(0)
                    now.set("2027-01-01T09:00:01Z", service_instances[0])
                    messages, tools = await asyncio.wait_for(seen, 1)
                    self.assertEqual({tool.name for tool in tools}, {_SET, _CANCEL})
                    self.assertFalse(any(msg.kind == "user" for msg in messages))
                    event = messages[-1].async_result
                    self.assertEqual(event.kind, "timer_fired")
                    self.assertEqual(event.payload["timer_id"], result["timer_id"])
                    self.assertEqual(event.payload["message"], "fixture")
                    self.assertEqual(_state(history, result["timer_id"]), ("completed", None, 1))
                    self.assertIsNone(history._db.execute("SELECT 1 FROM agents WHERE session_id = ?",
                                                           (private_session_id(_OTHER),)).fetchone())
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

    async def test_offline_runtime_does_not_offer_unbacked_calendar_tool(self):
        with closing(History(":memory:")) as history:
            async with running_agent(Settings(), history, object(), object(), session_id="offline",
                                     roles={"main": AgentRole(None, (_SET, _CANCEL))}) as (runtime, _):
                self.assertEqual({tool.name for tool in runtime._tools.specs}, {_CANCEL})
