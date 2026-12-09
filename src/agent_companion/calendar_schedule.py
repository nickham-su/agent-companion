"""日历规则：按当地日期生成候选时点，始终在 UTC 时间线上比较。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from io import BytesIO
import json
import os
from pathlib import Path
import re
from struct import error as StructError
from typing import TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


_FREQUENCIES = ("once", "daily", "weekly", "monthly")
_DATE_FIELDS = {"weekly": "weekdays", "monthly": "month_days"}
_TIME_PATTERN = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
_TIME = re.compile(_TIME_PATTERN)
_OFFSET = re.compile(rf"[+-]{_TIME_PATTERN}")
_AT = re.compile(rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}T{_TIME_PATTERN}(?::[0-5][0-9])?(?:Z|[+-]{_TIME_PATTERN})?")
# 即便每月仅选 31 日，并遇到夏令时跳过一个候选，一年也远多于所需。
_MAX_LOOKAHEAD_DAYS = 366
_Item = TypeVar("_Item", int, str)


class CalendarError(ValueError):
    """参数错误码；不包含模型提供的数据。"""


class _TzifStream(BytesIO):
    """TZif 解析器按定长读取；footer 缺换行时不能不断返回空字节。"""

    def read(self, size: int = -1) -> bytes:
        data = super().read(size)
        if size > 0 and len(data) != size:
            raise ValueError("truncated TZif")
        return data


@dataclass(frozen=True, slots=True)
class CalendarZone:
    name: str
    tz: tzinfo
    # 无 IANA 名称的本机时区直接保留 TZif 规则，不把当前偏移当作全年偏移。
    data: bytes | None = field(default=None, repr=False)

    @classmethod
    def restore(cls, name: str, data: bytes | None) -> "CalendarZone":
        if not isinstance(name, str) or not name:
            raise CalendarError("invalid_timezone")
        if data is not None:
            if not isinstance(data, bytes):
                raise CalendarError("invalid_timezone")
            try:
                zone = ZoneInfo.from_file(_TzifStream(data))
            except (ValueError, AssertionError, EOFError, IndexError, StructError):
                raise CalendarError("invalid_timezone") from None
            return cls(name, zone, data)
        if name.startswith(("+", "-")):
            if _OFFSET.fullmatch(name) is None:
                raise CalendarError("invalid_timezone")
            tz = datetime.fromisoformat(f"2000-01-01T00:00:00{name}").tzinfo
            assert tz is not None  # 偏移格式已检查。
            return cls(name, tz)
        return cls(name, ZoneInfo(name))

def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CalendarError("invalid_arguments")
    return result


def _file_zone(path: Path) -> CalendarZone:
    # Linux 和 macOS 的 /etc/localtime 都可能指向有可识别 IANA 名称的文件。
    resolved = path.resolve(strict=True)
    _, marker, key = resolved.as_posix().rpartition("/zoneinfo/")
    # 用实际文件的规则；避免同名系统数据和 Python tzdata 版本不同时悄悄换规则。
    return CalendarZone.restore(key if marker and key else "local", resolved.read_bytes())


def local_timezone() -> CalendarZone:
    try:
        setting = os.environ.get("TZ")
        if setting is None:
            return _file_zone(Path("/etc/localtime"))
        name = setting.removeprefix(":")
        if name.startswith("/"):
            return _file_zone(Path(name))
        return CalendarZone(name, ZoneInfo(name))
    except (OSError, RuntimeError, ValueError, ZoneInfoNotFoundError):
        raise CalendarError("local_timezone_unavailable") from None


def _local_instants(wall: datetime, zone: tzinfo) -> list[datetime]:
    """回转校验过滤跳过的当地时刻，消除普通时间的两个相等 fold。"""
    candidates = set()
    for fold in (0, 1):
        instant = wall.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == wall:
            candidates.add(instant)
    return sorted(candidates)


def _unique_array(values: object, valid: Callable[[_Item], bool]) -> list[_Item]:
    if not isinstance(values, list) or not values or not all(valid(value) for value in values):
        raise CalendarError("invalid_arguments")
    if len(set(values)) != len(values):
        raise CalendarError("invalid_arguments")
    return sorted(values)


def _parse_times(values: object) -> tuple[time, ...]:
    return tuple(map(time.fromisoformat, _unique_array(values,
                     lambda item: isinstance(item, str) and _TIME.fullmatch(item) is not None)))


def _parse_days(frequency: str, values: object) -> tuple[int, ...]:
    upper = 7 if frequency == "weekly" else 31
    return tuple(_unique_array(values, lambda n: type(n) is int and 1 <= n <= upper))


def _parse_at(value: object) -> datetime:
    if not isinstance(value, str) or _AT.fullmatch(value) is None:
        raise CalendarError("invalid_arguments")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise CalendarError("invalid_arguments") from None


@dataclass(frozen=True, slots=True)
class CalendarRule:
    frequency: str
    at: datetime | None = None
    times: tuple[time, ...] = ()
    days: tuple[int, ...] = ()

    def _selects(self, day: date) -> bool:
        return (self.frequency == "daily"
                or self.frequency == "weekly" and day.isoweekday() in self.days
                or self.frequency == "monthly" and day.day in self.days)

    def matches(self, instant: datetime, zone: tzinfo) -> bool:
        instant = instant.astimezone(UTC)
        if self.at is not None:
            return instant == self.at
        local = instant.astimezone(zone)
        if not self._selects(local.date()) or local.time() not in self.times:
            return False
        candidates = _local_instants(local.replace(tzinfo=None), zone)
        return bool(candidates) and candidates[0] == instant

    def next_after(self, cutoff: datetime, zone: tzinfo) -> datetime | None:
        cutoff = cutoff.astimezone(UTC)
        if self.at is not None:
            return self.at if self.at > cutoff else None
        day = cutoff.astimezone(zone).date()
        for _ in range(_MAX_LOOKAHEAD_DAYS + 1):
            if self._selects(day):
                for clock in self.times:
                    candidates = _local_instants(datetime.combine(day, clock), zone)
                    # 回拨时只选较早的那个真实时点，即使截止时间已越过它。
                    if candidates and candidates[0] > cutoff:
                        return candidates[0]
            if day == date.max:
                break
            day += timedelta(days=1)
        raise CalendarError("no_calendar_occurrence")

    def encode(self) -> str:
        if self.at is not None:
            return json.dumps({"frequency": self.frequency, "at": self.at.isoformat()})
        return json.dumps({"frequency": self.frequency, "times": [t.isoformat(timespec="minutes") for t in self.times],
                           "days": self.days})

    @classmethod
    def decode(cls, value: str) -> "CalendarRule":
        if not isinstance(value, str):
            raise CalendarError("invalid_arguments")
        try:
            rule = json.loads(value, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            raise CalendarError("invalid_arguments") from None
        if not isinstance(rule, dict) or (frequency := rule.get("frequency")) not in _FREQUENCIES:
            raise CalendarError("invalid_arguments")
        if frequency == "once":
            if rule.keys() != {"frequency", "at"}:
                raise CalendarError("invalid_arguments")
            at = _parse_at(rule["at"])
            if at.tzinfo is None:
                raise CalendarError("invalid_arguments")
            return cls(frequency, at=at.astimezone(UTC))
        if rule.keys() != {"frequency", "times", "days"}:
            raise CalendarError("invalid_arguments")
        if frequency == "daily" and rule["days"] != []:
            raise CalendarError("invalid_arguments")
        days = () if frequency == "daily" else _parse_days(frequency, rule["days"])
        return cls(frequency, times=_parse_times(rule["times"]), days=days)


def parse_schedule(args: dict) -> tuple[CalendarRule, CalendarZone, str | None]:
    frequency = args.get("frequency")
    if frequency not in _FREQUENCIES or ("message" in args and not isinstance(args["message"], str)):
        raise CalendarError("invalid_arguments")
    message = args.get("message")
    if message is not None:
        try:
            message.encode("utf-8")
        except UnicodeEncodeError:
            raise CalendarError("invalid_arguments") from None
    common = {"frequency", "timezone", "message"}
    days = ()
    times = ()
    at = None
    if frequency == "once":
        if args.keys() - (common | {"at"}):
            raise CalendarError("invalid_arguments")
        at = _parse_at(args.get("at"))
    else:
        day_field = _DATE_FIELDS.get(frequency)
        allowed = common | {"times"} | ({day_field} if day_field else set())
        if args.keys() - allowed:
            raise CalendarError("invalid_arguments")
        times = _parse_times(args.get("times"))
        if day_field is not None:
            days = _parse_days(frequency, args.get(day_field))
    if at is not None and at.tzinfo is not None:
        if "timezone" in args:
            raise CalendarError("invalid_arguments")
        zone = CalendarZone(at.isoformat()[-6:], at.tzinfo)
    elif "timezone" in args:
        name = args["timezone"]
        if not isinstance(name, str) or not name:
            raise CalendarError("invalid_timezone")
        try:
            zone = CalendarZone(name, ZoneInfo(name))
        except (ValueError, ZoneInfoNotFoundError):
            raise CalendarError("invalid_timezone") from None
    else:
        zone = local_timezone()

    if at is not None:
        if at.tzinfo is None:
            candidates = _local_instants(at, zone.tz)
            if not candidates:
                raise CalendarError("nonexistent_local_time")
            if len(candidates) > 1:
                raise CalendarError("ambiguous_local_time")
            at = candidates[0]
        else:
            at = at.astimezone(UTC)
    return CalendarRule(frequency, at=at, times=times, days=days), zone, message
