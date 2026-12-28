"""D25 验收：把 RAG 串进 /chat/stream（带引用回答 + 拒答）。

先补齐 app/prompts.py 的 TODO ①② 与 app/rag/pipeline.py 的 TODO ③，再跑：
    .venv/Scripts/python.exe examples/d25_rag_stream_practice.py

默认全部本地跑（不花 token）；若已配置 DEEPSEEK_API_KEY，第 5 项会自动做真实问答验证。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import llm_client  # noqa: E402
from app.main import app  # noqa: E402
from app.prompts import PROMPTS, build_messages  # noqa: E402
from app.rag.pipeline import RAGContext, format_context, get_index, retrieve_context  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402

PASS = "✓"


def auth_headers(**extra: str) -> dict[str, str]:
    client = TestClient(app)
    tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}", **extra}


def test_rag_prompt():
    """TODO ①②：rag 模板四要素 + context 注入顺序与向后兼容。"""
    print("=== 1. rag 模板与 context 注入 ===")
    assert "rag" in PROMPTS
    system = PROMPTS["rag"].system
    assert "约束：" in system and "格式：" in system, "TODO D25 ① 未填：rag system 缺少四要素"
    for keyword in ("角色", "任务", "约束", "格式", "[", "知识库"):
        assert keyword in system, f"rag system 缺少要素：{keyword}"

    base = build_messages("怎么登录", persona="rag")
    assert [m["role"] for m in base] == ["system", "user"]

    ctx = "[1]（来源：api_guide.md）\n调用 /login 获取 JWT。"
    msgs = build_messages("怎么登录", persona="rag", context=ctx)
    assert [m["role"] for m in msgs] == ["system", "system", "user"]
    assert ctx in msgs[1]["content"]
    assert msgs[0] == base[0] and msgs[-1] == base[-1]
    assert build_messages("hi", context="   ") == build_messages("hi"), "空白 context 应视作未传"
    print(f"  {PASS} rag system={len(system)} 字；context 插在 system 之后、user 之前")


def test_retrieve_context():
    """TODO ③：高召回 → 重排 → 带 [1][2] 编号资料块。"""
    print("\n=== 2. 检索编排与编号资料 ===")
    store, provider = get_index()
    ctx = retrieve_context("怎么登录", store, provider, top_k=3)
    assert len(ctx.hits) == 3 and [h.rank for h in ctx.hits] == [1, 2, 3]
    assert ctx.hits[0].chunk.chunk_id == "api_guide.md#0"
    assert "[1]" in ctx.text and "[2]" in ctx.text and "[3]" in ctx.text
    assert "api_guide.md" in ctx.text
    assert ctx.text.startswith(format_context(ctx.hits))
    assert retrieve_context("", store, provider) == RAGContext(text="", hits=[])
    print(f"      [1]={ctx.hits[0].chunk.chunk_id}（score={ctx.hits[0].score:.4f}）")
    print(f"  {PASS} 召回全库 + 重排 Top-3 + [1][2][3] 编号资料块均正确")


def test_sse_wiring():
    """SSE 接线：[META] 回显 use_rag/rag_hits/persona，事件顺序不变。"""
    print("\n=== 3. /chat/stream SSE 接线 ===")
    app.dependency_overrides[rate_limit_dependency] = lambda: None
    orig = llm_client.has_api_key
    llm_client.has_api_key = lambda: False  # 强制模拟流，不花 token
    try:
        client = TestClient(app)
        r = client.post(
            "/chat/stream",
            json={"message": "怎么登录？", "use_rag": True},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.21"}),
        )
        assert r.status_code == 200
        lines = [x.strip() for x in r.text.splitlines() if x.strip()]
        assert lines[0].startswith("data: [META] ")
        assert "persona=rag" in lines[0]
        assert "use_rag=1" in lines[0] and "rag_hits=3" in lines[0], lines[0]
        assert lines[-1] == "data: [DONE]"
        assert "[USAGE]" not in r.text
        print("      " + lines[0])

        r2 = client.post(
            "/chat/stream",
            json={"message": "hi"},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.21"}),
        )
        assert "use_rag=0" in r2.text and "rag_hits=0" in r2.text
        assert "persona=default" in r2.text
        print(f"  {PASS} 开启回显 rag_hits=3/persona=rag，关闭回显 0/default，事件顺序不变")
    finally:
        llm_client.has_api_key = orig
        app.dependency_overrides.pop(rate_limit_dependency, None)


def test_context_reaches_llm():
    """参数透传：context 真的到达 _open_stream → build_messages；top_k 边界生效。"""
    print("\n=== 4. 参数透传与边界 ===")
    captured: dict = {}
    orig_open = llm_client._open_stream
    orig_key = llm_client.has_api_key

    class FakeStream:
        """最小异步上下文管理器 + 空流，让 _real_stream 正常结束。"""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def __aiter__(self):
            async def empty():
                if False:
                    yield ""
            return empty()

    async def fake_open(message, temperature, persona="default", history=None, model="fast", context=None):
        captured["context"] = context
        captured["persona"] = persona
        return FakeStream(), FakeStream()

    llm_client._open_stream = fake_open
    llm_client.has_api_key = lambda: True
    try:
        import asyncio

        async def drain():
            async for _ in llm_client.stream_chat("怎么登录", persona="rag", context="[1] 登录资料"):
                pass

        asyncio.run(drain())
        assert captured.get("context") == "[1] 登录资料", f"context 未透传：{captured}"
        assert captured.get("persona") == "rag"
    finally:
        llm_client._open_stream = orig_open
        llm_client.has_api_key = orig_key

    app.dependency_overrides[rate_limit_dependency] = lambda: None
    try:
        client = TestClient(app)
        r = client.post(
            "/chat/stream",
            json={"message": "怎么登录？", "use_rag": True, "top_k": 1},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.22"}),
        )
        assert "rag_hits=1" in r.text
        assert client.post(
            "/chat/stream",
            json={"message": "hi", "top_k": 0},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.22"}),
        ).status_code == 422
    finally:
        app.dependency_overrides.pop(rate_limit_dependency, None)
    print(f"  {PASS} context 到达 _open_stream；top_k=1 生效、top_k=0 被 Pydantic 拦截")


def test_real_rag_if_key():
    """有 key 时真实验证「带引用回答」与「知识库外拒答」。"""
    print("\n=== 5. 真实 DeepSeek 验证 ===")
    if not llm_client.has_api_key():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    app.dependency_overrides[rate_limit_dependency] = lambda: None
    try:
        client = TestClient(app)
        headers = auth_headers(**{"X-Forwarded-For": "198.51.100.23"})
        r = client.post(
            "/chat/stream",
            json={"message": "怎么登录？", "use_rag": True},
            headers=headers,
        )
        assert r.status_code == 200
        # SSE 正文是一行一个 token，必须无分隔符拼接还原完整回复
        # （用 "\n".join 会把 [1] 拆成三行，导致误判）
        # 只排除明确的控制事件：模型可能把引用 "[1]" 的 "[" 单独流成一个 token
        event_prefixes = ("data: [META]", "data: [USAGE]", "data: [ERROR]", "data: [DONE]")
        body = "".join(
            line[6:] for line in r.text.splitlines()
            if line.startswith("data: ") and not line.startswith(event_prefixes)
        )
        assert "[1]" in body, f"回答应带 [1] 引用：{body}"
        print("      有依据回答：" + body[:160])

        r2 = client.post(
            "/chat/stream",
            json={"message": "火星上有几座金字塔？", "use_rag": True},
            headers=headers,
        )
        body2 = "".join(
            line[6:] for line in r2.text.splitlines()
            if line.startswith("data: ") and not line.startswith(event_prefixes)
        )
        print("      无依据拒答：" + body2[:160])
        assert any(k in body2 for k in ("知识库", "资料", "未找到", "没有相关")), "知识库外问题应明确拒答"
        print(f"  {PASS} 带引用回答与知识库外拒答均通过")
    finally:
        app.dependency_overrides.pop(rate_limit_dependency, None)


def main():
    test_rag_prompt()
    test_retrieve_context()
    test_sse_wiring()
    test_context_reaches_llm()
    test_real_rag_if_key()
    print("\nD25 全部验收通过 ✓")


if __name__ == "__main__":
    main()
