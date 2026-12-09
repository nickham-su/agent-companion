from datetime import UTC, datetime, time
import json
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from agent_companion.calendar_schedule import CalendarError, CalendarRule, CalendarZone, parse_schedule


# 无转换记录的合成 TZif v2，两个头分别对应 32 位和 64 位数据区。
_TZIF_V2_BLOCK = b"TZif2" + bytes(15) + pack(">6i", 0, 0, 0, 0, 1, 4) + pack(">ibb", 0, 0, 0) + b"UTC\0"
_TZIF_V2_NO_FOOTER = _TZIF_V2_BLOCK * 2
_TZIF_V2_FOOTER = b"\nUTC0\n"


def _next(schedule, after):
    rule, zone, _ = parse_schedule(schedule)
    return rule.next_after(datetime.fromisoformat(after), zone.tz)


class CalendarScheduleTest(unittest.TestCase):
    def test_one_time_formats_and_strict_future(self):
        for at, zone_fields in (("2027-01-15T09:00", {"timezone": "Asia/Shanghai"}),
                                ("2027-01-15T09:00:00+08:00", {}), ("2027-01-15T01:00Z", {})):
            args = {"frequency": "once", "at": at, **zone_fields}
            with self.subTest(at=at):
                self.assertEqual(_next(args, "2027-01-15T00:59:59Z"), datetime(2027, 1, 15, 1, tzinfo=UTC))
                self.assertIsNone(_next(args, "2027-01-15T01:00Z"))

    def test_daily_weekly_and_monthly_cartesian_product(self):
        daily = {"frequency": "daily", "times": ["18:00", "00:00", "12:00", "06:00"], "timezone": "UTC"}
        self.assertEqual(_next(daily, "2027-01-15T00:00Z").isoformat(), "2027-01-15T06:00:00+00:00")
        self.assertEqual(_next(daily, "2027-01-15T18:00Z").isoformat(), "2027-01-16T00:00:00+00:00")
        weekly = {"frequency": "weekly", "weekdays": [5, 1, 3], "times": ["15:00", "16:00"], "timezone": "UTC"}
        self.assertEqual(_next(weekly, "2027-01-15T15:30Z").isoformat(), "2027-01-15T16:00:00+00:00")
        self.assertEqual(_next(weekly, "2027-01-15T16:00Z").isoformat(), "2027-01-18T15:00:00+00:00")
        self.assertEqual(_next(weekly, "2027-01-18T16:00Z").isoformat(), "2027-01-20T15:00:00+00:00")
        monthly = {"frequency": "monthly", "month_days": [31, 1], "times": ["09:00", "18:00"], "timezone": "UTC"}
        self.assertEqual(_next(monthly, "2027-02-01T09:00Z").isoformat(), "2027-02-01T18:00:00+00:00")
        self.assertEqual(_next(monthly, "2027-02-01T18:00Z").isoformat(), "2027-03-01T09:00:00+00:00")
        self.assertEqual(_next(dict(monthly, month_days=[31]), "2027-01-31T18:00Z").isoformat(),
                         "2027-03-31T09:00:00+00:00")

    def test_daylight_saving_compares_absolute_instants(self):
        daily = {"frequency": "daily", "times": ["02:30"], "timezone": "America/New_York"}
        # 2027-03-14 没有 02:30。前后两次分别是 EST/EDT。
        self.assertEqual(_next(daily, "2027-03-13T00:00Z").isoformat(), "2027-03-13T07:30:00+00:00")
        self.assertEqual(_next(daily, "2027-03-13T07:30Z").isoformat(), "2027-03-15T06:30:00+00:00")
        daily["times"] = ["01:30"]
        self.assertEqual(_next(daily, "2027-11-07T05:00Z").isoformat(), "2027-11-07T05:30:00+00:00")
        rule, zone, _ = parse_schedule(daily)
        self.assertTrue(rule.matches(datetime.fromisoformat("2027-11-07T05:30Z"), zone.tz))
        self.assertFalse(rule.matches(datetime.fromisoformat("2027-11-07T06:30Z"), zone.tz))
        # 06:15Z 已在第二段 01:xx；第二个 01:30 不得重复计划。
        self.assertEqual(_next(daily, "2027-11-07T06:15Z").isoformat(), "2027-11-08T06:30:00+00:00")
        for wall, error in (("2027-03-14T02:30", "nonexistent_local_time"),
                            ("2027-11-07T01:30", "ambiguous_local_time")):
            with self.assertRaisesRegex(CalendarError, error):
                parse_schedule({"frequency": "once", "at": wall, "timezone": daily["timezone"]})
        self.assertEqual(_next({"frequency": "once", "at": "2027-11-07T01:30-05:00"},
                               "2027-11-07T05:45Z").isoformat(), "2027-11-07T06:30:00+00:00")

    def test_local_timezone_is_fixed_at_creation_and_unknown_fails(self):
        daily = {"frequency": "daily", "times": ["09:00"]}
        with patch.dict("os.environ", {"TZ": "America/New_York"}):
            rule, zone, _ = parse_schedule(daily)
        with patch.dict("os.environ", {"TZ": "Asia/Shanghai"}):
            restored = CalendarZone.restore(zone.name, zone.data)
            now = datetime.fromisoformat("2027-07-01T12:00Z")
            self.assertEqual(CalendarRule.decode(rule.encode()).next_after(now, restored.tz).isoformat(),
                             "2027-07-01T13:00:00+00:00")
            self.assertEqual(_next({"frequency": "once", "at": "2027-07-01T09:00"}, "2027-07-01T00:00Z").isoformat(),
                             "2027-07-01T01:00:00+00:00")
        with patch.dict("os.environ", {"TZ": "not-a-real-timezone"}):
            with self.assertRaisesRegex(CalendarError, "local_timezone_unavailable"):
                parse_schedule(daily)

    def test_unnamed_tzif_localtime_is_snapshotted(self):
        # 构造含春秋切换的 TZif v1 测试文件；删除后仍可恢复。
        spring = int(datetime(2027, 3, 14, 7, tzinfo=UTC).timestamp())
        autumn = int(datetime(2027, 11, 7, 6, tzinfo=UTC).timestamp())
        fixture = (b"TZif" + bytes(16) + pack(">6i", 0, 0, 0, 2, 2, 8)
                   + pack(">2i", spring, autumn) + bytes((1, 0))
                   + pack(">ibbibb", -18000, 0, 0, -14400, 1, 4) + b"EST\0EDT\0")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            local = Path(directory, "localtime")
            local.write_bytes(fixture)
            with patch.dict("os.environ", {"TZ": f":{local}"}):
                _, resolved, _ = parse_schedule({"frequency": "daily", "times": ["09:00"]})
        self.assertEqual(resolved.name, "local")
        self.assertIsNotNone(resolved.data)
        restored = CalendarZone.restore(resolved.name, resolved.data).tz
        for month in (1, 7):
            instant = datetime(2027, month, 1, tzinfo=UTC)
            self.assertEqual(instant.astimezone(restored).utcoffset(),
                             instant.astimezone(ZoneInfo("America/New_York")).utcoffset())

    def test_tzif_v2_footer_must_be_complete(self):
        complete = _TZIF_V2_NO_FOOTER + _TZIF_V2_FOOTER
        zone = CalendarZone.restore("fixture", complete)
        self.assertEqual(datetime(2027, 1, 1, tzinfo=UTC).astimezone(zone.tz).tzname(), "UTC")
        program = """
import sys
from agent_companion.calendar_schedule import CalendarError, CalendarZone
try:
    CalendarZone.restore('fixture', sys.stdin.buffer.read())
except CalendarError as error:
    assert str(error) == 'invalid_timezone'
else:
    raise AssertionError('invalid TZif was accepted')
"""
        for name, data in (("before-first-newline", _TZIF_V2_NO_FOOTER),
                           ("without-last-newline", complete[:-1]),
                           ("wrong-first-byte", _TZIF_V2_NO_FOOTER + b"xUTC0\n")):
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-c", program], input=data, capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_persisted_rules_reject_bad_shapes_and_values(self):
        for raw in ('{}', '[]', 'null', '{', '[' * 2000,
                    '{"frequency":"weekly","frequency":"daily","days":[],"times":["09:00"]}'):
            with self.subTest(raw=raw[:100]), self.assertRaises(CalendarError):
                CalendarRule.decode(raw)
        daily = {"frequency": "daily", "times": ["09:00"], "days": []}
        weekly = dict(daily, frequency="weekly", days=[1])
        monthly = dict(daily, frequency="monthly", days=[31])
        for rule in (dict(daily, frequency=[]), dict(daily, frequency="other"), dict(daily, times=[]),
                     dict(daily, times=["09:00+01:00"]), dict(daily, times=["09:00", "09:00"]),
                     dict(daily, days=[1]), dict(daily, days=None), dict(daily, extra=True),
                     dict(weekly, days=[True]), dict(weekly, days=[1.0]), dict(weekly, days=[8]),
                     dict(monthly, days=[]), dict(monthly, days=[32]), dict(monthly, days=[31, 31]),
                     {"frequency": "once", "at": "2027-01-01T09:00"}, {"frequency": "once", "at": 100}):
            with self.subTest(rule=rule), self.assertRaises(CalendarError):
                CalendarRule.decode(json.dumps(rule))
        for rule in (daily, weekly, monthly, {"frequency": "once", "at": "2027-01-01T09:00:00+00:00"}):
            decoded = CalendarRule.decode(json.dumps(rule))
            self.assertEqual(CalendarRule.decode(decoded.encode()), decoded)

    def test_search_is_bounded_and_still_skips_missing_dates_and_dst(self):
        malformed = CalendarRule("monthly", times=(time(9),), days=(32,))
        with self.assertRaisesRegex(CalendarError, "no_calendar_occurrence"):
            malformed.next_after(datetime(2027, 1, 1, tzinfo=UTC), UTC)
        # 2024-03-31 在巴黎没有 02:30，4 月没有 31 日；下一次在 5 月。
        self.assertEqual(_next({"frequency": "monthly", "month_days": [31], "times": ["02:30"],
                                "timezone": "Europe/Paris"}, "2024-03-30T00:00Z").isoformat(),
                         "2024-05-31T00:30:00+00:00")

    def test_rejects_invalid_parameters(self):
        daily = {"frequency": "daily", "times": ["09:00"], "timezone": "UTC"}
        weekly = dict(daily, frequency="weekly", weekdays=[1])
        monthly = dict(daily, frequency="monthly", month_days=[1])
        once = {"frequency": "once", "at": "2027-01-15T09:00+08:00"}
        for args in ({}, {"frequency": []}, {"frequency": "once"}, dict(once, timezone="UTC"),
                     dict(once, at="2027-01-15"), dict(once, at="2027-02-30T09:00Z"),
                     dict(once, at="2027-01-15T09:00+04:99"), dict(once, times=["09:00"]),
                     dict(daily, times=[]), dict(daily, times="09:00"), dict(daily, times=["9:00"]),
                     dict(daily, times=["24:00"]), dict(daily, times=["09:00", "09:00"]),
                     dict(daily, month_days=[1]), dict(daily, at="2027-01-15T09:00"),
                     dict(daily, timezone=0), dict(daily, timezone="../not-allowed"), dict(daily, message=None),
                     dict(daily, unexpected=True), dict(weekly, weekdays=[True]), dict(weekly, weekdays=[8]),
                     dict(weekly, weekdays=[1, 1]), dict(weekly, weekdays=[1.0]),
                     dict(monthly, month_days=[0]), dict(monthly, month_days=[1, 1]),
                     dict(monthly, month_days=[32]), dict(monthly, weekdays=[1])):
            with self.subTest(args=args), self.assertRaises(CalendarError):
                parse_schedule(args)
