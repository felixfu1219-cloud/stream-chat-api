"""D20-2: 会话记忆 —— 给客服机器人装上"记性"。

为什么需要它？
    LLM 本身是无状态的：每次请求都是全新的一轮 messages。要让它记得上一轮
    说过什么，就得由服务端把历史消息存下来，下次调用时拼进 messages 数组
    （app/prompts.py 的 build_messages() 已经支持 history 参数）。

工程要点（也是真实项目里最容易踩的坑）：
    1. 会话要隔离：不同 session_id 之间不能串话
    2. 历史要有上界：只保留最近 MAX_TURNS 轮，否则 token 成本随对话轮次线性爆炸
    3. 会话要有 TTL：长期不活跃的内存会话要清理，防止内存泄漏
    4. 出错不写回：流式中途 [ERROR] 时，半截回复不能污染历史

当前实现是进程内内存字典（教学用）。生产环境应换成 Redis，
并加用户归属校验（防止 A 用户拿 B 用户的 session_id 读历史）。
"""

import time
import uuid

MAX_TURNS = 6          # 最多保留最近 6 轮（12 条消息）
TTL_SECONDS = 900      # 15 分钟不活跃视为过期

# 结构：{session_id: {"messages": [{"role":..., "content":...}, ...], "last_active": float}}
SESSIONS: dict[str, dict] = {}


def prune_expired(*, now: float | None = None) -> int:
    """清理过期会话，返回清理条数。now 可注入，方便单测不同时间点。"""
    now = time.time() if now is None else now
    expired = [
        sid for sid, data in SESSIONS.items()
        if now - data["last_active"] > TTL_SECONDS
    ]
    for sid in expired:
        del SESSIONS[sid]
    return len(expired)


def get_or_create(session_id: str | None) -> str:
    """有 session_id 就复用（并刷新活跃时间），没有就新建一个。

    顺带调用 prune_expired() 清理过期会话——这是内存存储里很经济的做法：
    不需要额外起一个定时线程，在请求入口顺手做惰性清理。
    """
    prune_expired()
    if session_id and session_id in SESSIONS:
        SESSIONS[session_id]["last_active"] = time.time()
        return session_id

    new_id = uuid.uuid4().hex[:12]
    SESSIONS[new_id] = {"messages": [], "last_active": time.time()}
    return new_id


def get_history(session_id: str) -> list[dict[str, str]]:
    """取会话历史（返回副本，防止调用方误改内部状态）；不存在返回空列表。"""
    data = SESSIONS.get(session_id)
    if data is None:
        return []
    data["last_active"] = time.time()
    return list(data["messages"])


def append_turn(session_id: str, user_msg: str, assistant_msg: str) -> None:
    """追加一轮问答，并裁剪到最近 MAX_TURNS 轮。"""
    data = SESSIONS.get(session_id)
    if data is None:
        return

    messages = data["messages"]
    messages.append({"role": "user", "content": user_msg})
    messages.append({"role": "assistant", "content": assistant_msg})
    # 按"轮"裁剪，1 轮 = 2 条，永远不会把一对问答拆开
    data["messages"] = messages[-(MAX_TURNS * 2):]
    data["last_active"] = time.time()
