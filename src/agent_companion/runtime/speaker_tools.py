"""仅暴露给已绑定飞书私聊的主 Agent；工具参数不包含账号、联系人或模板。"""

import json
import logging
from sqlite3 import Error as SQLiteError
from typing import Any

from ..protocol import ChannelUser, FeishuContactInput, TextSender, TextSendResult, ToolSpec
from ..speech.speaker import SpeakerProfile, SpeakerProfiles
from ..storage.sqlite import FeishuBindingError
from .sqlite_access import SQLiteAccess
from .tools import Tool, ToolContext


STATUS = "get_speaker_matching_status"
AUTHORIZE = "set_speaker_capture_authorization"
CLEAR = "clear_speaker_information"
SPEAKER_MUTATION_TOOLS = frozenset((AUTHORIZE, CLEAR))
SPEAKER_TOOL_NAMES = SPEAKER_MUTATION_TOOLS | {STATUS}
_LOG = logging.getLogger(__name__)
_RETRY_NOTICE = "已清空声音信息。请再试一次；如果还是听不见，我们可以检查麦克风和音频路由。"


def _status(profile: SpeakerProfile) -> dict[str, str]:
    authorization = {None: "未决定", True: "已授权", False: "已拒绝或取消"}
    return {"authorization": authorization[profile.authorization],
            "matching": "已生效" if profile.effective else "未生效"}


def make_speaker_tools(service: SpeakerProfiles, user: ChannelUser, *, session_id: str, agent_id: str,
                       sqlite: SQLiteAccess, send_text: TextSender) -> tuple[Tool, ...]:
    def allowed(context: ToolContext) -> bool:
        return context.session_id == session_id and context.agent_id == agent_id

    def source(args: dict[str, Any], context: ToolContext) -> FeishuContactInput | None:
        ref = args.get("request_ref")
        return context.feishu_contact_refs.get(ref) if allowed(context) and isinstance(ref, str) else None

    def result(value: dict[str, Any]) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    async def query(args: dict[str, Any], context: ToolContext) -> str:
        ask = args.get("ask_on_opening", False)
        if args.keys() - {"ask_on_opening"} or type(ask) is not bool:
            return '{"error":"invalid_arguments"}'
        if not allowed(context):
            return '{"error":"not_feishu_main_contact"}'
        try:
            profile = await sqlite(service.profile, user)
            status: dict[str, Any] = _status(profile)
            if ask:
                declare = context.declare_voice_opening
                status["ask_on_opening"] = profile.authorization is None and declare is not None and declare()
            return result(status)
        except (SQLiteError, FeishuBindingError) as exc:
            _LOG.warning("speaker status unavailable (error_type=%s)", type(exc).__name__)
            return '{"error":"speaker_state_unavailable"}'

    async def authorize(args: dict[str, Any], context: ToolContext) -> str:
        enabled = args.get("enabled")
        if args.keys() != {"enabled", "request_ref"} or type(enabled) is not bool:
            return '{"error":"invalid_arguments"}'
        if source(args, context) is None:
            return '{"error":"current_feishu_contact_input_required"}'
        try:
            return result(_status(await sqlite(service.authorize, user, enabled)))
        except (SQLiteError, FeishuBindingError) as exc:
            _LOG.warning("speaker authorization unavailable (error_type=%s)", type(exc).__name__)
            return '{"error":"speaker_state_unavailable"}'

    async def clear(args: dict[str, Any], context: ToolContext) -> str:
        if args.keys() != {"request_ref"}:
            return '{"error":"invalid_arguments"}'
        origin = source(args, context)
        if origin is None:
            return '{"error":"current_feishu_contact_input_required"}'
        try:
            profile = await sqlite(service.profile, user)
        except (SQLiteError, FeishuBindingError) as exc:
            _LOG.warning("speaker reset unavailable (error_type=%s)", type(exc).__name__)
            return '{"error":"speaker_state_unavailable"}'
        profile.clear()
        status: dict[str, Any] = {"cleared": True, **_status(profile)}
        if origin == "private_text":
            # 正常回复在通话中可能会走 TTS；救急文字需要一条独立的文字回执。
            try:
                status["text_notice_sent"] = await send_text(_RETRY_NOTICE) is TextSendResult.SENT
            except Exception as exc:
                _LOG.warning("speaker reset text notice unavailable (error_type=%s)", type(exc).__name__)
                status["text_notice_sent"] = False
        return result(status)

    def spec(name: str, description: str) -> ToolSpec:
        properties: dict[str, Any] = {}
        if name == STATUS:
            properties["ask_on_opening"] = {
                "type": "boolean",
                "description": "只在准备于紧接的下一条纯语音回复中询问授权时设为 true；普通查询省略。",
            }
        if name in SPEAKER_MUTATION_TOOLS:
            properties["request_ref"] = {
                "type": "string",
                "description": "Runtime 标注的、当次真正提出这项请求的那一条消息的引用；不能引用同批的其他消息。",
            }
        if name == AUTHORIZE:
            properties["enabled"] = {"type": "boolean"}
        return ToolSpec(name, description, {
            "type": "object", "additionalProperties": False, "properties": properties,
            "required": [] if name == STATUS else list(properties),
        })

    return (
        Tool(spec(STATUS, "查询当前联系人的声音采集授权和匹配是否已经生效。"), query, reject_duplicate_keys=True),
        Tool(spec(AUTHORIZE, "启用或停用当前联系人的声音采集授权。"), authorize,
             reject_duplicate_keys=True, serial_per_request=True, record_result_on_shutdown=True),
        Tool(spec(CLEAR, "清空当前联系人的声音匹配模板和采集进度，不更改采集授权。"), clear,
             reject_duplicate_keys=True, serial_per_request=True, record_result_on_shutdown=True),
    )
