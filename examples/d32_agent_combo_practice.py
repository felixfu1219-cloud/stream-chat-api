"""D32 验收：组合工具实战 —— 「订单 A1001 能退吗？」= 查订单 + 查售后政策。

运行：
    .venv/Scripts/python.exe examples/d32_agent_combo_practice.py

1-5 项用本地逻辑 / 假 SDK 验证契约（不花 token）；第 6 项在有 key 时真跑一次 DeepSeek。
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm_client  # noqa: E402
from app.agent.combo import (  # noqa: E402
    KNOWLEDGE_TOOL_NAME,
    SUPPORT_REGISTRY,
    search_knowledge,
)
from app.agent.runner import GuardConfig, run_agent, run_agent_real  # noqa: E402
from app.tools import REGISTRY, TOOLS  # noqa: E402

PASS = "✓"


def make_usage(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_cache_hit_tokens=0,
        prompt_cache_miss_tokens=prompt,
    )


def make_tc(tc_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=tc_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


def make_client(responses):
    calls: list[dict] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            snapshot = dict(kwargs)
            snapshot["messages"] = list(kwargs.get("messages", []))
            calls.append(snapshot)
            index = len(calls) - 1
            if index >= len(responses):
                raise AssertionError(f"超出预期的第 {index + 1} 次 LLM 调用")
            message, usage = responses[index]
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    return client, calls


def tool_decision(*calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(content=None, tool_calls=list(calls))


def text_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=text, tool_calls=None)


def test_search_knowledge_direct():
    """知识库工具本身：结构化返回、出处正确、top_k 钳制、空查询不出错。"""
    print("=== 1. search_knowledge 工具返回结构 ===")
    result = search_knowledge("签收后多久可以无理由退货")
    assert result["query"] == "签收后多久可以无理由退货"
    assert result["count"] == len(result["hits"]) >= 1
    top = result["hits"][0]
    for key in ("rank", "source", "title", "chunk_id", "score", "text"):
        assert key in top, f"命中缺少字段 {key}: {top}"
    assert top["source"] == "product_policy.md", f"出处不对：{top['source']}"
    assert "7 天" in top["text"], top["text"]
    assert top["rank"] == 1 and 0 <= top["score"] <= 1.0
    ids = [h["chunk_id"] for h in result["hits"]]
    assert len(ids) == len(set(ids)), "命中 chunk_id 不应重复"

    assert search_knowledge("退货", top_k=1)["count"] == 1
    assert search_knowledge("退货", top_k=99)["count"] <= 5, "top_k 应被钳制到 5"

    empty = search_knowledge("   ")  # 空白查询直接返回空结果
    assert empty["count"] == 0 and "未找到" in empty["note"], empty
    print(f"  {PASS} 命中 {result['count']} 条，Top-1={top['chunk_id']} score={top['score']}，含「7 天」原文")


def test_tool_schema_and_errors():
    """注册中心契约：schema 校验 + safe_call 信封。"""
    print("\n=== 2. 知识库工具的 Schema 与错误信封 ===")
    bad_cases = [
        ({}, "缺必填 query"),
        ({"query": "退"}, "query 过短"),
        ({"query": "退货政策", "top_k": "three"}, "top_k 类型错误"),
    ]
    for args, label in bad_cases:
        envelope = json.loads(SUPPORT_REGISTRY.safe_call(KNOWLEDGE_TOOL_NAME, args))
        assert envelope["ok"] is False, f"{label} 应被拒绝"
        assert envelope["error"] == "INVALID_ARGUMENTS", (label, envelope)
        assert envelope["tool"] == KNOWLEDGE_TOOL_NAME

    ok = json.loads(
        SUPPORT_REGISTRY.safe_call(KNOWLEDGE_TOOL_NAME, '{"query":"退款多久到账","top_k":2}')
    )
    assert ok["ok"] is True and ok["tool"] == KNOWLEDGE_TOOL_NAME
    data = ok["data"]
    assert data["count"] == 2
    assert any("工作日" in h["text"] for h in data["hits"]), "退款到账政策未命中"
    print(f"  {PASS} 三类非法参数均返回 INVALID_ARGUMENTS，合法调用返回 2 条依据")


def test_registry_composition():
    """组合注册中心只做加法：默认 REGISTRY 与 TOOLS 旧契约不变。"""
    print("\n=== 3. 组合注册中心与旧契约隔离 ===")
    assert SUPPORT_REGISTRY.names() == ["get_order_status", "search_knowledge"]
    assert len(SUPPORT_REGISTRY.schemas()) == 2
    assert REGISTRY.names() == ["get_order_status"], "默认 REGISTRY 不应被改动"
    assert len(TOOLS) == 1, "阶段 1 的 TOOLS 常量必须保持 1 个工具"
    print(f"  {PASS} SUPPORT_REGISTRY 含 2 个工具，默认 REGISTRY / TOOLS 保持原样")


def test_combo_flow_fake_sdk():
    """「A1001 能退吗」组合链路：订单工具 → 知识库工具 → 综合结论。"""
    print("\n=== 4. 组合链路（假 SDK）===")
    final_answer = (
        "订单 A1001 已发货但尚未签收。按《电商售后与配送政策》（product_policy.md），"
        "签收后 7 天内可申请无理由退货（商品需完好、配件齐全），因此签收后 7 天内可以退。"
    )
    responses = [
        (
            tool_decision(make_tc("c1", "get_order_status", '{"order_id":"A1001"}')),
            make_usage(40, 12),
        ),
        (
            tool_decision(
                make_tc("c2", "search_knowledge", '{"query":"签收后多久可以无理由退货"}')
            ),
            make_usage(60, 15),
        ),
        (text_reply(final_answer), make_usage(80, 30)),
    ]
    client, calls = make_client(responses)

    result = asyncio.run(
        run_agent(
            client,
            "订单 A1001 能退吗？",
            registry=SUPPORT_REGISTRY,
            persona="agent_support",
        )
    )
    assert result.finish_reason == "final", result.finish_reason
    assert result.steps == 3 and result.llm_calls == 3
    assert [r.tool for r in result.tool_calls] == ["get_order_status", "search_knowledge"]
    assert [r.step for r in result.tool_calls] == [1, 2]
    assert all(r.ok for r in result.tool_calls)

    # 两件工具的事实分别进入模型上下文
    order_env = json.loads(result.tool_calls[0].result)
    assert order_env["data"]["status"] == "已发货"
    rag_env = json.loads(result.tool_calls[1].result)
    assert rag_env["data"]["hits"][0]["source"] == "product_policy.md"
    assert any("7 天" in h["text"] for h in rag_env["data"]["hits"])

    # 每一轮决策都带齐两个工具 schema
    assert [s["function"]["name"] for s in calls[0]["tools"]] == [
        "get_order_status",
        "search_knowledge",
    ]
    for call in calls:
        assert call["extra_body"]["thinking"] == {"type": "disabled"}
    assert calls[2]["messages"] == result.messages
    assert result.final_text == final_answer
    assert result.usage["total_tokens"] == 237
    print(f"  {PASS} 订单(已发货) + 政策(签收后 7 天) 两条依据拼出结论，steps=3 usage=237")


def test_combo_recovery_and_parallel():
    """组合场景的纠错与并行：首轮参数错 → 次轮并行调两工具 → 收尾。"""
    print("\n=== 5. 组合内纠错 + 同轮并行 ===")
    responses = [
        (tool_decision(make_tc("c1", "get_order_status", "{}")), None),  # 缺 order_id
        (
            tool_decision(
                make_tc("c2", "get_order_status", '{"order_id":"A1003"}'),
                make_tc("c3", "search_knowledge", '{"query":"质量问题 多久可以换货"}'),
            ),
            None,
        ),
        (text_reply("订单 A1003 已签收；签收后 15 天内质量问题可换货，运费平台承担。"), None),
    ]
    client, calls = make_client(responses)

    result = asyncio.run(
        run_agent(client, "A1003 有质量问题想换货", registry=SUPPORT_REGISTRY, persona="agent_support")
    )
    assert result.finish_reason == "final" and result.steps == 3
    assert [(r.step, r.tool, r.ok, r.error) for r in result.tool_calls] == [
        (1, "get_order_status", False, "INVALID_ARGUMENTS"),
        (2, "get_order_status", True, None),
        (2, "search_knowledge", True, None),
    ]
    rag_env = json.loads(result.tool_calls[2].result)
    assert any("15 天" in h["text"] for h in rag_env["data"]["hits"]), "换货时限未检索到"
    assert len(calls) == 3
    # 同轮两个 tool 消息按 tool_call_id 一一对应
    tool_ids = [m["tool_call_id"] for m in result.messages if m["role"] == "tool"]
    assert tool_ids == ["c1", "c2", "c3"], tool_ids
    print(f"  {PASS} 缺参 → 纠错 → 同轮并行两工具 → 引用「15 天换货」收尾")


def test_real_combo_if_key():
    """有 key 时真实 DeepSeek 跑「A1001 能退吗」。"""
    print("\n=== 6. 真实 DeepSeek 组合场景 ===")
    if not llm_client.has_api_key():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    guard = GuardConfig(max_steps=5, max_llm_calls=8, max_tool_calls=6)
    result = asyncio.run(
        run_agent_real(
            "订单 A1001 现在能退吗？",
            registry=SUPPORT_REGISTRY,
            persona="agent_support",
            guard=guard,
        )
    )
    print(f"      finish_reason={result.finish_reason} steps={result.steps} llm_calls={result.llm_calls}")
    for rec in result.tool_calls:
        print(f"      工具 step={rec.step} {rec.tool}({rec.arguments}) ok={rec.ok} err={rec.error}")
    print(f"      答复：{result.final_text}")
    print(f"      usage：{result.usage}")

    assert result.finish_reason == "final", result.finish_reason
    used = {r.tool for r in result.tool_calls if r.ok}
    assert "get_order_status" in used, f"模型未查询订单状态：{used}"
    assert "search_knowledge" in used, f"模型未检索知识库：{used}"
    text = result.final_text
    assert ("7 天" in text or "七天" in text) and ("签收" in text), text
    assert "已发货" in text or "A1001" in text, text
    print(f"  {PASS} 真实模型自主完成「查订单 + 查政策 + 综合判断」")


def main():
    test_search_knowledge_direct()
    test_tool_schema_and_errors()
    test_registry_composition()
    test_combo_flow_fake_sdk()
    test_combo_recovery_and_parallel()
    test_real_combo_if_key()
    print("\nD32 全部验收通过 ✓")


if __name__ == "__main__":
    main()
