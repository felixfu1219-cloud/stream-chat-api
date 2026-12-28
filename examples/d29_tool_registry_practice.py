"""D29 验收：Agent 工具注册中心（注册 / Schema 校验 / 超时 / 错误封装 / 向后兼容）。

运行：
    .venv/Scripts/python.exe examples/d29_tool_registry_practice.py

全部本地跑，不花 token。
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.registry import ToolError, ToolRegistry, ToolSpec  # noqa: E402
from app.tools import ORDERS, REGISTRY, TOOLS, execute_tool  # noqa: E402

PASS = "✓"


def test_register_and_schema():
    """注册中心结构与 OpenAI Schema 导出。"""
    print("=== 1. 注册与 Schema ===")
    assert REGISTRY.names() == ["get_order_status"]
    assert TOOLS == REGISTRY.schemas(), "旧 TOOLS 常量应与注册中心同源"
    spec = REGISTRY.get("get_order_status")
    assert isinstance(spec, ToolSpec) and spec.side_effect is False
    schema = spec.as_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_order_status"
    assert schema["function"]["parameters"]["required"] == ["order_id"]
    assert schema["function"]["parameters"]["properties"]["order_id"]["type"] == "string"
    assert REGISTRY.get("not-exist") is None

    local = ToolRegistry()
    try:
        local.register(ToolSpec(name="", description="", parameters={}, handler=lambda a: a))
        raise AssertionError("空工具名应被拒绝")
    except ValueError:
        pass
    local.register(spec)
    try:
        local.register(spec)
        raise AssertionError("重复注册应被拒绝")
    except ValueError:
        pass
    print(f"  {PASS} 注册 {REGISTRY.names()}，Schema 与阶段 1 TOOLS 一致，空名/重复注册拒绝")


def test_call_and_safe_call():
    """正常调用与 safe_call 信封。"""
    print("\n=== 2. 正常调用与信封 ===")
    raw = json.loads(REGISTRY.call_raw("get_order_status", '{"order_id":"a1001"}'))
    assert raw["order_id"] == "A1001" and raw["status"] == "已发货" and raw["amount"] == 399

    ok = json.loads(REGISTRY.safe_call("get_order_status", {"order_id": "A1002"}))
    assert ok["ok"] is True and ok["tool"] == "get_order_status"
    assert ok["data"]["status"] == "待付款" and ok["data"]["eta"] is None

    missing = json.loads(REGISTRY.safe_call("get_order_status", '{"order_id":"NONE"}'))
    assert missing["ok"] is True and "error" in missing["data"], "业务层未找到应作为正常返回"
    print(f"  {PASS} call_raw 订单归一化正常，safe_call 返回 ok=True 信封，业务未找到不误报工具异常")


def test_schema_validation():
    """JSON Schema 子集校验：required / type / enum / minLength / 坏 JSON。"""
    print("\n=== 3. 参数校验 ===")
    cases = [
        ('{"order_id": 1001}', "类型错误"),
        ('{}', "缺必填"),
        ('not json', "非法 JSON"),
        ('["A1001"]', "非对象 JSON"),
    ]
    for arg, label in cases:
        try:
            REGISTRY.call_raw("get_order_status", arg)
            raise AssertionError(f"{label} 应抛 ToolError(INVALID_ARGUMENTS)")
        except ToolError as exc:
            assert exc.code == "INVALID_ARGUMENTS" and exc.tool == "get_order_status", (label, exc)

    local = ToolRegistry()
    local.register(
        ToolSpec(
            name="search",
            description="搜索",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "maxLength": 10},
                    "kind": {"type": "string", "enum": ["faq", "policy"]},
                },
                "required": ["query"],
            },
            handler=lambda a: a,
        )
    )
    for args in ({"query": "a"}, {"query": "abcdefghijk"}, {"query": "退货", "kind": "other"}):
        try:
            local.call_raw("search", args)
            raise AssertionError(f"{args} 应被拒绝")
        except ToolError as exc:
            assert exc.code == "INVALID_ARGUMENTS"
    assert json.loads(local.call_raw("search", {"query": "退货", "kind": "policy"})) == {
        "query": "退货", "kind": "policy"
    }
    print(f"  {PASS} required/type/enum/长度/坏 JSON 全部拦截，合法参数放行")


def test_unknown_tool_and_timeout():
    """未知工具、超时保护与异常封装。"""
    print("\n=== 4. 未知工具、超时与异常封装 ===")
    try:
        REGISTRY.call_raw("hallucinated_tool", "{}")
        raise AssertionError("未知工具应抛 ToolError")
    except ToolError as exc:
        assert exc.code == "UNKNOWN_TOOL" and exc.tool == "hallucinated_tool"
    unknown = json.loads(REGISTRY.safe_call("hallucinated_tool", "{}"))
    assert unknown == {
        "ok": False, "tool": "hallucinated_tool", "error": "UNKNOWN_TOOL",
        "message": "未知工具：hallucinated_tool",
    }

    local = ToolRegistry()

    def slow(_args):
        time.sleep(0.3)
        return {"done": True}

    def boom(_args):
        raise RuntimeError("模拟下游故障")

    local.register(ToolSpec(name="slow", description="慢工具", parameters={}, handler=slow))
    local.register(ToolSpec(name="boom", description="异常工具", parameters={}, handler=boom))

    t0 = time.perf_counter()
    safe = json.loads(local.safe_call("slow", {}, timeout=0.05))
    elapsed = time.perf_counter() - t0
    assert safe["ok"] is False and safe["error"] == "TIMEOUT", safe
    assert elapsed < 0.25, f"超时未按时返回：{elapsed:.3f}s"

    err = json.loads(local.safe_call("boom", {}))
    assert err["ok"] is False and err["error"] == "EXECUTION_ERROR"
    print(f"  {PASS} UNKNOWN_TOOL / TIMEOUT（{elapsed:.3f}s 返回）/ EXECUTION_ERROR 均结构化")


def test_stage1_compatibility():
    """阶段 1 公开接口零改动：ORDERS / TOOLS / execute_tool。"""
    print("\n=== 5. 阶段 1 接口兼容 ===")
    assert set(ORDERS) == {"A1001", "A1002", "A1003"}
    assert len(TOOLS) == 1 and TOOLS[0]["function"]["name"] == "get_order_status"
    hit = json.loads(execute_tool("get_order_status", '{"order_id":"a1002"}'))
    assert hit["status"] == "待付款" and "error" not in hit
    miss = json.loads(execute_tool("get_order_status", '{"order_id":"NONE"}'))
    assert "error" in miss
    assert "error" in json.loads(execute_tool("unknown", "{}"))
    print(f"  {PASS} ORDERS/TOOLS/execute_tool 行为与阶段 1 完全一致")


def main():
    test_register_and_schema()
    test_call_and_safe_call()
    test_schema_validation()
    test_unknown_tool_and_timeout()
    test_stage1_compatibility()
    print("\nD29 全部验收通过 ✓")


if __name__ == "__main__":
    main()
