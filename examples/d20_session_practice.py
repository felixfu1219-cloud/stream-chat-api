"""D20-2 验收：多轮会话记忆是否接通主服务。

先补齐 app/session.py 的 3 处 TODO，再跑：
    .venv/Scripts/python.exe examples/d20_session_practice.py

前 4 项不依赖真实 API key；最后一项在检测到 DEEPSEEK_API_KEY 时真跑两轮客服对话。
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import app.llm_client as llm_client  # noqa: E402
import app.main as main_mod  # noqa: E402
from app.main import app, event_stream  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402
from app.session import (  # noqa: E402
    MAX_TURNS,
    SESSIONS,
    append_turn,
    get_history,
    get_or_create,
    prune_expired,
)

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS = "✓"


def test_create_and_reuse():
    """TODO ①：新建会话 / 复用会话 / 空串按未传处理。"""
    print("=== 1. 会话创建与复用 ===")
    SESSIONS.clear()
    sid = get_or_create(None)
    assert isinstance(sid, str) and len(sid) == 12, f"新 id 不对：{sid!r}"
    assert sid in SESSIONS and SESSIONS[sid]["messages"] == []
    assert get_or_create(sid) == sid, "已有 id 应原样复用"
    assert len(get_or_create("")) == 12, "空串应视为未传并新建会话"
    assert SESSIONS[sid]["last_active"] > 0
    print(f"  {PASS} 新建={sid}，复用/空串处理正确")


def test_history_and_trim():
    """TODO ②③：多轮累积 + 按轮裁剪。"""
    print("\n=== 2. 历史累积与裁剪 ===")
    SESSIONS.clear()
    sid = get_or_create(None)
    for i in range(1, MAX_TURNS + 4):  # 塞超过上限的轮数
        append_turn(sid, f"问题{i}", f"回答{i}")
    hist = get_history(sid)
    assert len(hist) == MAX_TURNS * 2, f"历史条数={len(hist)}，应为 {MAX_TURNS * 2}"
    assert hist[0] == {"role": "user", "content": f"问题4"}, f"裁剪起点不对：{hist[0]}"
    assert hist[-1] == {"role": "assistant", "content": f"回答{MAX_TURNS + 3}"}
    assert get_history("not-exist") == [], "不存在的会话应返回空列表"
    append_turn("not-exist", "a", "b")  # 不应抛 KeyError
    print(f"  {PASS} 保留最近 {MAX_TURNS} 轮，起点={hist[0]['content']}，未知会话安全")


def test_prune_expired():
    """TTL 惰性清理（已给全实现，验证可用）。"""
    print("\n=== 3. 过期会话清理 ===")
    SESSIONS.clear()
    sid = get_or_create(None)
    SESSIONS[sid]["last_active"] = time.time() - 1000
    assert prune_expired() == 1, "超过 TTL 的会话应被清理"
    assert sid not in SESSIONS
    print(f"  {PASS} 15 分钟不活跃会话已清理")


async def test_sse_multiturn():
    """端到端：同一 session_id 两轮，第 2 轮送给 LLM 的 history 含上一轮问答。"""
    print("\n=== 4. SSE 多轮透传（模拟流）===")
    SESSIONS.clear()
    seen: list[dict] = []
    orig_stream_chat = main_mod.stream_chat
    orig_has_key = llm_client.has_api_key

    async def fake_stream_chat(message, temperature=0.7, persona="default",
                               usage_sink=None, model="fast", history=None):
        seen.append({"message": message, "history": list(history or [])})
        yield "收到"

    main_mod.stream_chat = fake_stream_chat
    llm_client.has_api_key = lambda: False
    try:
        events1 = [e.strip() async for e in event_stream("我叫小明", 0.7, "alice")]
        assert events1[0].startswith("data: [META]") and "session_id=" in events1[0]
        sid = events1[0].split("session_id=")[1].split()[0]
        assert seen[0]["history"] == [], "第 1 轮历史应为空"

        events2 = [e.strip() async for e in event_stream("我叫什么？", 0.7, "alice", session_id=sid)]
        assert f"session_id={sid}" in events2[0], "第 2 轮 [META] 应回显同一个 session_id"
        assert seen[1]["history"] == [
            {"role": "user", "content": "我叫小明"},
            {"role": "assistant", "content": "收到"},
        ], f"第 2 轮 history 不对：{seen[1]['history']}"
        assert events1[-1] == events2[-1] == "data: [DONE]"
        print(f"  {PASS} session_id={sid}，第 2 轮送进 LLM 的 history={seen[1]['history']}")
    finally:
        main_mod.stream_chat = orig_stream_chat
        llm_client.has_api_key = orig_has_key


def test_real_multiturn():
    """有 key 时真跑两轮：我叫小明 → 我叫什么？"""
    if not llm_client.has_api_key():
        print("\n=== 5. 真实 DeepSeek 两轮：跳过（未设 key）===")
        return
    print("\n=== 5. 真实 DeepSeek 两轮对话 ===")
    client = TestClient(app)
    tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    def ask(msg, sid=None):
        body = {"message": msg, "persona": "concise"}
        if sid:
            body["session_id"] = sid
        r = client.post("/chat/stream", json=body, headers=headers)
        assert r.status_code == 200
        lines = [x.strip() for x in r.text.splitlines() if x.strip()]
        meta = lines[0]
        sid_out = meta.split("session_id=")[1].split()[0]
        usage = [x for x in lines if x.startswith("data: [USAGE]")]
        content = "".join(
            x[len("data: "):] for x in lines[1:]
            if x.startswith("data: ") and not x.startswith("data: [")
        )
        return sid_out, content, usage[0] if usage else None

    sid1, c1, u1 = ask("我叫小明，记住一下")
    sid2, c2, u2 = ask("我叫什么？", sid1)
    assert sid1 == sid2, "两轮 session_id 不一致"
    assert u2, "第 2 轮缺少 [USAGE]"
    print(f"  {PASS} session_id={sid1}")
    print(f"      第 1 轮：{c1}  |  {u1}")
    print(f"      第 2 轮：{c2}  |  {u2}")


async def main():
    test_create_and_reuse()
    test_history_and_trim()
    test_prune_expired()
    await test_sse_multiturn()
    test_real_multiturn()
    print("\nD20-2 全部验收通过 ✓")


if __name__ == "__main__":
    asyncio.run(main())
