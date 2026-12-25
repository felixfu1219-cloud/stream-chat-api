"""D20-1 验收：模型别名注册表 + 参数一路透传到 SDK。

先补齐 3 处 TODO：
    ① app/models.py  MODEL_ALIASES
    ② app/models.py  get_model()
    ③ app/llm_client.py  _open_stream() 里的 model=

然后跑：
    .venv/Scripts/python.exe examples/d20_model_practice.py

前 3 项不依赖真实 API key；最后一项在检测到 DEEPSEEK_API_KEY 时才会真调一次 fast。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import app.llm_client as llm_client  # noqa: E402
from app.main import app, event_stream  # noqa: E402
from app.models import get_model, list_model_aliases  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS, FAIL = "✓", "✗"


def test_registry():
    """TODO ①②：别名映射与未知回退。"""
    print("=== 1. 模型注册表 ===")
    aliases = list_model_aliases()
    assert set(aliases) >= {"fast", "pro"}, f"别名不全：{aliases}（TODO ① 没填？）"
    assert get_model("fast") == "deepseek-flash", f"fast 映射错：{get_model('fast')}"
    assert get_model("pro") == "deepseek-v4-pro", f"pro 映射错：{get_model('pro')}"
    assert get_model("unknown") == "deepseek-flash", "未知别名应回退 fast"
    assert get_model(None) == "deepseek-flash", "None 应回退 fast"
    print(f"  {PASS} 别名={aliases}，fast/pro/未知回退均正确")


async def test_sdk_model_selection():
    """TODO ③：验证 alias 真的传到 SDK 的 create(model=...)。"""
    print("\n=== 2. SDK 调用选型（假 client，不花 token）===")
    import openai

    captured: dict = {}

    class FakeDelta:
        content = "好"

    class FakeChoice:
        delta = FakeDelta()

    class FakeChunk:
        choices = [FakeChoice()]
        usage = None

    class FakeStream:
        def __aiter__(self):
            async def gen():
                yield FakeChunk()
            return gen()

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return FakeStream()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    orig_async_openai = openai.AsyncOpenAI
    orig_has_key = llm_client.has_api_key
    openai.AsyncOpenAI = lambda **kwargs: FakeClient()
    llm_client.has_api_key = lambda: True
    try:
        tokens = [t async for t in llm_client.stream_chat("你好", model="pro")]
        assert "".join(tokens) == "好"
        assert captured.get("model") == "deepseek-v4-pro", (
            f"SDK 收到的 model={captured.get('model')} —— TODO ③ 没换成 get_model(model)？"
        )
        print(f"  {PASS} model=pro → SDK 实际收到 {captured['model']}")
    finally:
        openai.AsyncOpenAI = orig_async_openai
        llm_client.has_api_key = orig_has_key


async def test_meta_echo():
    """[META] 必须回显 model，客户端才知道这次用的是哪个档位。"""
    print("\n=== 3. SSE [META] 回显 model（模拟流）===")
    orig_has_key = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        events = [e.strip() async for e in event_stream("你好", 0.7, "alice", model="pro") if e.strip()]
        assert events[0].startswith("data: [META]"), f"首条不是 [META]：{events[0]}"
        assert "model=pro" in events[0], f"[META] 缺少 model=pro：{events[0]}"
        assert events[-1] == "data: [DONE]"
        print(f"  {PASS} {events[0]}")
    finally:
        llm_client.has_api_key = orig_has_key


def test_real_fast():
    """有 key 时真调一次 fast，确认 [USAGE] 与 [DONE] 仍完好。"""
    if not llm_client.has_api_key():
        print("\n=== 4. 真实 DeepSeek 验证：跳过（未设 DEEPSEEK_API_KEY）===")
        return
    print("\n=== 4. 真实 DeepSeek 验证（fast 档）===")
    client = TestClient(app)
    tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
    r = client.post(
        "/chat/stream",
        json={"message": "Say OK", "model": "fast"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r.status_code == 200, f"HTTP {r.status_code}"
    lines = [x.strip() for x in r.text.splitlines() if x.strip()]
    assert "model=fast" in lines[0]
    assert any(x.startswith("data: [USAGE]") for x in lines), "缺少 [USAGE]"
    assert lines[-1] == "data: [DONE]"
    usage = [x for x in lines if x.startswith("data: [USAGE]")][0]
    print(f"  {PASS} {lines[0]}\n      {usage}")


async def main():
    test_registry()
    await test_sdk_model_selection()
    await test_meta_echo()
    test_real_fast()
    print("\nD20-1 全部验收通过 ✓")


if __name__ == "__main__":
    asyncio.run(main())
