"""日历定时器附表；单条条件写入负责取消与推进的竞态判定。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
import sqlite3


CALENDAR_TIMER_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS calendar_timers (
        timer_id TEXT PRIMARY KEY NOT NULL,
        session_id TEXT NOT NULL REFERENCES agents(session_id),
        peer_open_id TEXT NOT NULL,
        rule TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        zone_data BLOB,
        message TEXT,
        status TEXT NOT NULL CHECK (status IN ('active', 'completed', 'expired', 'cancelled', 'failed')),
        next_fire_at TEXT,
        fire_count INTEGER NOT NULL DEFAULT 0,
        CHECK ((status = 'active') = (next_fire_at IS NOT NULL))
    )""",
    """CREATE INDEX IF NOT EXISTS calendar_timers_due ON calendar_timers(next_fire_at, timer_id)
       WHERE status = 'active'""",
)


@dataclass(frozen=True, slots=True)
class CalendarTimerRow:
    timer_id: str
    session_id: str = field(repr=False)
    peer_open_id: str = field(repr=False)
    rule: str = field(repr=False)
    zone_name: str
    zone_data: bytes | None = field(repr=False)
    message: str | None = field(repr=False)
    next_fire_at: str  # UTC ISO 8601 with +00:00, lexicographically sortable
    fire_count: int = 0


@dataclass(frozen=True, slots=True)
class CalendarTimerScheduleRow:
    """查询快照，不包含会话身份或提醒内容。"""

    timer_id: str
    rule: str = field(repr=False)
    zone_name: str
    zone_data: bytes | None = field(repr=False)
    next_fire_at: str
    fire_count: int


class CalendarTimerStore:
    def __init__(self, connection: Callable[[], sqlite3.Connection]) -> None:
        self._connection = connection

    def create(self, row: CalendarTimerRow) -> None:
        db = self._connection()
        with db:
            db.execute("""INSERT INTO calendar_timers
                          (timer_id, session_id, peer_open_id, rule, zone_name, zone_data, message, status, next_fire_at)
                          VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
                       (row.timer_id, row.session_id, row.peer_open_id, row.rule, row.zone_name, row.zone_data,
                        row.message, row.next_fire_at))

    def first_active(self) -> CalendarTimerRow | None:
        row = self._connection().execute("""SELECT timer_id, session_id, peer_open_id, rule, zone_name, zone_data,
                                                 message, next_fire_at, fire_count
                                            FROM calendar_timers WHERE status = 'active'
                                            ORDER BY next_fire_at, timer_id LIMIT 1""").fetchone()
        return CalendarTimerRow(**dict(row)) if row is not None else None

    def active_for_session(self, session_id: str) -> list[CalendarTimerScheduleRow]:
        rows = self._connection().execute("""SELECT timer_id, rule, zone_name, zone_data, next_fire_at, fire_count
                                             FROM calendar_timers WHERE session_id = ? AND status = 'active'""",
                                          (session_id,))
        return [CalendarTimerScheduleRow(**dict(row)) for row in rows]

    def advance(self, row: CalendarTimerRow, *, next_fire_at: datetime | None, status: str, increment: bool) -> bool:
        db = self._connection()
        with db:
            changed = db.execute("""UPDATE calendar_timers SET next_fire_at = ?, status = ?, fire_count = fire_count + ?
                                    WHERE timer_id = ? AND status = 'active' AND next_fire_at = ? AND fire_count = ?""",
                                 (instant_key(next_fire_at) if next_fire_at is not None else None, status, int(increment),
                                  row.timer_id, row.next_fire_at, row.fire_count)).rowcount
        return changed == 1

    def cancel(self, session_id: str, timer_id: str) -> bool:
        db = self._connection()
        with db:
            changed = db.execute("""UPDATE calendar_timers SET status = 'cancelled', next_fire_at = NULL
                                    WHERE timer_id = ? AND session_id = ? AND status = 'active'""",
                                 (timer_id, session_id)).rowcount
        return changed == 1


def instant_key(instant: datetime) -> str:
    # 统一使用 UTC；精确到微秒，避免持久化后比较发生舍入。
    return instant.astimezone(UTC).isoformat(timespec="microseconds")
