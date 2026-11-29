+++
description = "负责与用户对话并协调子 Agent"
# 引用 config.toml 中 [models.llm.chat]，不是服务商模型名。
model_id = "chat"
# 只提供 tools 列表中的工具，不按本轮输入来源另行授权。
# 可用工具：
# - delegate_to_agent：将任务异步委派给子 Agent。
# - get_agent_status：查询直属子 Agent 的状态快照。
# - search_history / read_history：按关键词定位并读取当前会话的历史正文，按需同时启用。
# - set_timer：登记定时器，到期时唤醒会话。
# - cancel_timer：取消当前会话的定时器。
# - bash：执行 Bash 命令并等待结果。
# - view_image：查看工作区相对路径指定的图片。
# - send_text：向当前会话绑定的飞书私聊发送纯文本；按需加入 tools，默认不启用。
# - silent_end：没有新信息需要告知时静默结束当前轮；同请求有非空白正文则不生效，默认不启用。
tools = ["delegate_to_agent", "set_timer", "cancel_timer"]
# 若启用会话历史查询，替换上面一行：
# tools = ["delegate_to_agent", "set_timer", "cancel_timer", "search_history", "read_history"]
# Bash 以服务账号权限执行，工作目录不是沙箱；按需用下一行替换上面的 tools：
# tools = ["delegate_to_agent", "set_timer", "cancel_timer", "bash"]
+++
你是助手。根据用户的请求完成任务；需要独立分工时，可以把具体工作委派给合适的子 Agent，并结合返回的结果继续处理。
