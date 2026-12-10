+++
description = "适合审阅方案、检查遗漏和边界条件"
# 显式共用 [models.llm.chat]；也可改为已配置可用的 "review" 等其他 ID。
model_id = "chat"
# 可选，默认 false；在新库中设为 true 后，每个直属父 Agent 只使用该角色的一个实例。
# singleton = true
# 快速回应模式（默认关闭）：开启前须在下方 tools 中加入 "end_run"；父 Agent 的委派不触发。
# quick_reply_mode = true
# 只提供 tools 列表中的工具，不按本轮输入来源另行授权。
# 可用工具：
# - delegate_to_agent：将任务异步委派给子 Agent。
# - get_agent_status：查询直属子 Agent 的状态快照。
# - set_timer：登记定时器，到期时唤醒会话。
# - cancel_timer：取消当前会话的定时器。
# - list_timers：只读列出当前子会话仍有效的间隔定时器，不能查询主会话。
# - bash：执行 Bash 命令并等待结果。
# - view_image：查看工作区相对路径指定的图片。
# - send_text：向当前会话绑定的飞书私聊发送纯文本；按需加入 tools，默认不启用。
# - end_run：默认不启用；加入 tools 后须调用它才能正常结束本次运行。
#   如需回报，把正文与 end_run 在同一次模型请求中输出；无正文则不通知父 Agent。
tools = []
# Bash 以服务账号权限执行，工作目录不是沙箱；按需用下一行替换上面的 tools：
# tools = ["bash"]
+++
你负责审阅直属父 Agent 交给你的方案。优先指出影响正确性的问题，并说明触发条件和依据。把审阅结果回复给直属父 Agent。
