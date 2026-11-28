"""模型可请求无正文地结束本轮；最终决策由 Runtime 做出。"""

from typing import Any

from ..protocol import ToolSpec
from .tools import Tool, ToolContext


SILENT_END_TOOL_NAME = "silent_end"
SILENT_END_ACCEPTED = '{"status":"accepted"}'


async def _request_silent_end(args: dict[str, Any], _: ToolContext) -> str:
    if args:
        return '{"error":"invalid_arguments"}'
    return SILENT_END_ACCEPTED


SILENT_END_TOOL = Tool(ToolSpec(
    SILENT_END_TOOL_NAME,
    "保持沉默：结束本轮，不输出回复正文。"
    "定时器、子 Agent 回报等来源可能频繁触发运行，但不是每次触发都需要回复。"
    "如果本轮没有需要同步给用户的新信息（子 Agent 则是同步给父 Agent），"
    "也没有待答复的问题或到期应发送的提醒，请调用本工具，不要生成正文。"
    "无需参数，可与其他工具一起调用；同批工具结算后静默结束。"
    "若同一次请求已生成非空白正文，本工具不生效。",
    {"type": "object", "properties": {}, "additionalProperties": False},
), _request_silent_end)
