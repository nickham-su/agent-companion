"""本会话的只读历史工具。"""

import json
from math import isfinite
from typing import Any

from ..protocol import ToolSpec
from ..storage.sqlite import History, HistoryText
from .sqlite_access import SQLiteAccess
from .tools import Tool, ToolContext


SEARCH_HISTORY = "search_history"
READ_HISTORY = "read_history"
_KEYWORD_LIMIT = 256
_MATCH_LIMIT = 10
_NEIGHBOR_LIMIT = 5
_SQLITE_INT_MAX = 2**63 - 1
# JSON 单个字符最多使用 6 字节，正文预算与固定元数据合计低于通用工具层的 8 KiB。
_EXCERPT_CHARS = 100
_READ_CHARS = 1000


def _encode(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _item(row: HistoryText) -> dict[str, Any]:
    return {"message_id": row.message_id, "created_at": row.created_at, "kind": row.kind}


def _integer(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _time_bound(args: dict[str, Any], key: str) -> float | None:
    if key not in args:
        return None
    value = args[key]
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError
    return float(value)


def make_history_tools(history: History, sqlite: SQLiteAccess) -> tuple[Tool, Tool]:
    async def search(args: dict[str, Any], context: ToolContext) -> str:
        keyword = args.get("keyword")
        limit = args.get("limit", 5)
        if (args.keys() - {"keyword", "since", "until", "limit"} or not isinstance(keyword, str)
                or not 1 <= len(keyword) <= _KEYWORD_LIMIT or not keyword.strip()
                or not _integer(limit, 1, _MATCH_LIMIT)):
            return '{"error":"invalid_arguments"}'
        try:
            since, until = _time_bound(args, "since"), _time_bound(args, "until")
        except (ValueError, OverflowError):
            return '{"error":"invalid_arguments"}'
        if since is not None and until is not None and since >= until:
            return '{"error":"invalid_arguments"}'
        rows = await sqlite(history.search_excerpts, context.session_id, keyword=keyword, since=since, until=until,
                            limit=limit, excerpt_chars=_EXCERPT_CHARS)
        return _encode({"matches": [dict(_item(row), excerpt=row.text) for row in rows]})

    async def read(args: dict[str, Any], context: ToolContext) -> str:
        message_id = args.get("message_id")
        before, after, offset = (args.get(key, 0) for key in ("before", "after", "offset"))
        if (args.keys() - {"message_id", "before", "after", "offset"}
                or not _integer(message_id, 1, _SQLITE_INT_MAX)
                or not _integer(before, 0, _NEIGHBOR_LIMIT) or not _integer(after, 0, _NEIGHBOR_LIMIT)
                or not _integer(offset, 0, _SQLITE_INT_MAX)):
            return '{"error":"invalid_arguments"}'
        rows = await sqlite(history.read_window, context.session_id, message_id, before=before, after=after)
        if not rows:
            return '{"error":"not_found"}'
        length = _READ_CHARS // len(rows)
        messages = []
        for row in rows:
            start = offset if row.message_id == message_id else 0
            if start > len(row.text):
                return '{"error":"invalid_offset"}'
            end = start + length
            messages.append(dict(_item(row), text=row.text[start:end], offset=start,
                                 next_offset=end if end < len(row.text) else None))
        return _encode({"messages": messages})

    return (
        Tool(ToolSpec(SEARCH_HISTORY, "在当前会话按字面关键词查历史，返回相关度最高的原文摘录和消息 ID。"
                      "需要原文或上下文时，用 message_id 调用 read_history。", {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "minLength": 1, "maxLength": _KEYWORD_LIMIT},
                "since": {"type": "number", "description": "Unix 秒，含下界"},
                "until": {"type": "number", "description": "Unix 秒，不含上界"},
                "limit": {"type": "integer", "minimum": 1, "maximum": _MATCH_LIMIT, "default": 5},
            },
            "required": ["keyword"], "additionalProperties": False,
        }), search, reject_duplicate_keys=True),
        Tool(ToolSpec(READ_HISTORY, "按消息 ID 读取当前会话原文，可附带前后的消息。"
                      "若 next_offset 不为 null，以该条消息的 message_id 和 next_offset 作为 offset 继续读。", {
            "type": "object",
            "properties": {
                "message_id": {"type": "integer", "minimum": 1, "maximum": _SQLITE_INT_MAX},
                "before": {"type": "integer", "minimum": 0, "maximum": _NEIGHBOR_LIMIT, "default": 0},
                "after": {"type": "integer", "minimum": 0, "maximum": _NEIGHBOR_LIMIT, "default": 0},
                "offset": {"type": "integer", "minimum": 0, "maximum": _SQLITE_INT_MAX, "default": 0,
                           "description": "锚点正文中从 0 开始的字符位置"},
            },
            "required": ["message_id"], "additionalProperties": False,
        }), read, reject_duplicate_keys=True),
    )
