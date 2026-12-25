"""D16 测试：LLM 错误处理 + 流式端到端。

覆盖：
1. 真实/模拟两种模式下 SSE 协议格式正确
2. chunk 粒度可以是任意长度（模拟真实 token 不分字）
3. LLMError 在流内部转成 [ERROR] 事件，而不是让整个请求崩掉
4. 错误后仍以 [DONE] 收尾，客户端能正常关闭连接
5. 错误分类：可重试 vs 不可重试

运行：
    .venv/Scripts/python.exe examples/test_d16.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import app.llm_client as llm_client  # noqa: E402
from app.llm_client import (  # noqa: E402
    LLMError,
    _classify_sdk_error,
    has_api_key,
    stream_chat,
)
from app.main import app  # noqa: E402

# 用 dependency_overrides 跳过限流（D11 学到的技巧），避免连续测试被 429 误伤
from app.ratelimit import rate_limit_dependency  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

client = TestClient(app)


def get_token():
    resp = client.post("/login", json={"username": "alice", "password": "alice123"})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def test_1_sse_format_with_mock():
    """测试1：模拟流模式下 SSE 协议正确（无 key 也能跑，不花 token）"""
    print("=== 1. 模拟流 SSE 格式 ===")
    original = llm_client.has_api_key
    llm_client.has_api_key = lambda: False  # 强制模拟流
    try:
        token = get_token()
        resp = client.post(
            "/chat/stream",
            json={"message": "你好", "temperature": 0.5},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        lines = [line for line in resp.text.splitlines() if line.strip()]
        assert lines[0].startswith("data: [META]"), "首条应是 META 事件"
        assert lines[-1] == "data: [DONE]", "末条应是 DONE"
        assert all(line.startswith("data: ") for line in lines), "所有行都是 data: 格式"
        assert "[ERROR]" not in resp.text, "正常流不应有错误事件"
        print(f"  {len(lines)} 条 data 消息，格式正确 ✓")
        print(f"  首条: {lines[0]}")
        print(f"  正文样例: {lines[1]} / {lines[2]}（注意一次 2 个字，模拟真实 chunk）")
    finally:
        llm_client.has_api_key = original


def test_2_chunk_arbitrary_length():
    """测试2：chunk 可以是任意长度（前端不能假设一个 chunk 一个字）"""
    print("\n=== 2. chunk 任意粒度 ===")
    chunks = []
    for token in asyncio.run(_collect_mock("测试")):
        chunks.append(token)
    lengths = {len(c) for c in chunks}
    assert all(len(c) == 2 for c in chunks[:-1]), "模拟流按 2 字一组"
    print(f"  共 {len(chunks)} 个 chunk，长度集合={lengths} ✓")
    print("  真实 LLM 的 chunk 长度不固定，前端只管拼接即可")


async def _collect_mock(msg):
    original = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        out = []
        async for token in stream_chat(msg, force_mock=True):
            out.append(token)
        return out
    finally:
        llm_client.has_api_key = original


def test_3_error_event_in_stream():
    """测试3：LLM 失败时发 [ERROR] 事件，而不是让请求崩掉——这是 D16 核心"""
    print("\n=== 3. 流内部错误处理 ===")
    # monkeypatch stream_chat 让它抛 LLMError，模拟 API 失败
    original_stream = llm_client.stream_chat

    async def failing_stream(*args, **kwargs):
        raise LLMError("模拟 API 超时", retryable=True)
        yield  # 让它成为异步生成器

    llm_client.stream_chat = failing_stream
    try:
        # main.py 是 `from app.llm_client import stream_chat`，要替换 main 里的引用
        import app.main as main_module

        original_main_stream = main_module.stream_chat
        main_module.stream_chat = failing_stream
        try:
            token = get_token()
            resp = client.post(
                "/chat/stream",
                json={"message": "你好"},
                headers={"Authorization": f"Bearer {token}"},
            )
            # 关键：HTTP 仍 200（SSE 流已开始，状态码改不了）
            assert resp.status_code == 200
            assert "[ERROR] code=LLM_ERROR" in resp.text, "应有 ERROR 事件"
            assert "模拟 API 超时" in resp.text, "ERROR 事件带错误信息"
            assert resp.text.rstrip().endswith("data: [DONE]"), "错误后仍以 DONE 收尾"
            print("  HTTP 200（流已开始，状态码无法改）✓")
            print("  流内 [ERROR] 事件携带错误信息 ✓")
            print("  以 [DONE] 正常收尾 ✓")
            for line in resp.text.splitlines():
                if line.strip():
                    print(f"    {line}")
        finally:
            main_module.stream_chat = original_main_stream
    finally:
        llm_client.stream_chat = original_stream


def test_4_error_classification():
    """测试4：错误分类——可重试 vs 不可重试"""
    print("\n=== 4. 错误分类 ===")
    # 用通用异常测分类兜底（不依赖具体 SDK 异常类）
    timeout_err = _classify_sdk_error(TimeoutError("网络超时"))
    assert timeout_err.retryable is False, "非 SDK 异常默认不可重试（兜底策略）"
    print(f"  通用异常 → retryable={timeout_err.retryable}（保守兜底）")

    # 可重试的判定在 _classify_sdk_error 里针对 SDK 异常类型
    # 这里验证 LLMError 结构正确
    err = LLMError("test", retryable=True)
    assert err.retryable is True and err.message == "test"
    print("  LLMError 结构正确（message / retryable / original）✓")


def test_5_real_mode_if_key():
    """测试5：有 key 时走真实模式（跳过无 key 环境）"""
    print("\n=== 5. 真实 API 模式 ===")
    if not has_api_key():
        print("  未配置 key，跳过真实调用（自测脚本已验证）")
        return
    token = get_token()
    resp = client.post(
        "/chat/stream",
        json={"message": "说句你好", "temperature": 0.5},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    assert "[META]" in resp.text and "[DONE]" in resp.text
    assert "[ERROR]" not in resp.text, f"真实调用不应报错：{resp.text[:200]}"
    print("  真实 DeepSeek 流式调用成功，无 ERROR ✓")


if __name__ == "__main__":
    print("=" * 60)
    print(f"D16 测试 · 当前模式：{'真实 DeepSeek' if has_api_key() else '模拟流'}")
    print("=" * 60)
    test_1_sse_format_with_mock()
    test_2_chunk_arbitrary_length()
    test_3_error_event_in_stream()
    test_4_error_classification()
    test_5_real_mode_if_key()
    print("\n" + "=" * 60)
    print("全部测试通过 ✓")
    print("=" * 60)
