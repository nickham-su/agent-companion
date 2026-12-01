"""模型可请求结束本次运行；最终决策由 Runtime 做出。"""

from typing import Any

from ..protocol import ToolSpec
from .tools import Tool, ToolContext


END_RUN_TOOL_NAME = "end_run"
END_RUN_ACCEPTED = '{"status":"accepted"}'


async def _request_end_run(args: dict[str, Any], _: ToolContext) -> str:
    if args:
        return '{"error":"invalid_arguments"}'
    return END_RUN_ACCEPTED


END_RUN_TOOL = Tool(ToolSpec(
    END_RUN_TOOL_NAME,
    "结束本次运行。只输出正文或不输出都不会结束；完成任务后请调用本工具。"
    "参数为空对象 {}，可与正文和其他工具同时输出；同批工具结算后结束。"
    "如需向父 Agent 回报，请在调用本工具的同一次响应中输出回报正文；无正文则不通知父 Agent。",
    {"type": "object", "properties": {}, "additionalProperties": False},
), _request_end_run)
