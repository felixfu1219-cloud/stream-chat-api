"""D30 验收：Agent 单步 ReAct（决策 → 执行 → 回填 → 生成）。

运行：
    .venv/Scripts/python.exe examples/d30_agent_loop_practice.py

1-5 项用假 SDK 验证契约（不花 token）；第 6 项在有 DEEPSEEK_API_KEY 时真跑一次。
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm_client  # noqa: E402
from app.agent.loop import (  # noqa: E402
    AgentResult,
    _execute_tool_calls,
    run_step,
    run_step_real,
)
from app.tools import REGISTRY  # noqa: E402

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


def make_client(responses: list[tuple[SimpleNamespace, SimpleNamespace | None]]):
    """假 SDK：按顺序返回 (assistant_message, usage)，并记录每次 create 的入参。"""
    calls: list[dict] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            index = len(calls) - 1
            if index >= len(responses):
                raise AssertionError(f"超出预期的第 {index + 1} 次 LLM 调用")
            message, usage = responses[index]
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    return client, calls


def test_single_tool_step():
    """单工具完整链路：决策带 tools → 执行 → 回填 → 生成不带 tools。"""
    print("=== 1. 单工具单步链路（假 SDK）===")
    decision = SimpleNamespace(
        content=None,
        tool_calls=[make_tc("call_1", "get_order_status", '{"order_id":"A1001"}')],
    )
    final = SimpleNamespace(content="订单 A1001 已发货，预计 2026-12-27 送达。", tool_calls=None)
    client, calls = make_client([(decision, make_usage(30, 10)), (final, make_usage(50, 20))])

    result = asyncio.run(
        run_step(
            client, "查一下订单 A1001 到哪了？",
            registry=REGISTRY, persona="support", model="pro",
        )
    )
    assert isinstance(result, AgentResult)
    assert result.finish_reason == "final"
    assert result.final_text == "订单 A1001 已发货，预计 2026-12-27 送达。"
    assert len(result.tool_calls) == 1
    rec = result.tool_calls[0]
    assert rec.tool == "get_order_status" and rec.ok is True and rec.error is None
    assert rec.step == 1 and rec.duration_ms >= 0
    assert json.loads(rec.result)["data"]["status"] == "已发货"

    # LLM 入参契约
    assert len(calls) == 2
    assert calls[0]["model"] == "deepseek-v4-pro", "模型别名应转成真实模型名"
    assert calls[0]["tools"] == REGISTRY.schemas()
    assert "tools" not in calls[1], "生成轮不应再传 tools"
    for call in calls:
        assert call["extra_body"]["thinking"] == {"type": "disabled"}

    # 回填消息契约
    msgs = result.messages
    assert msgs[-2]["role"] == "assistant" and msgs[-2]["tool_calls"][0]["id"] == "call_1"
    assert msgs[-1]["role"] == "tool", f"末条应为 tool 消息：{msgs[-1]}"
    assert msgs[-1]["tool_call_id"] == "call_1"
    envelope = json.loads(msgs[-1]["content"])
    assert envelope["ok"] is True and envelope["tool"] == "get_order_status"
    assert envelope["data"]["order_id"] == "A1001"
    assert calls[1]["messages"] == msgs, "生成轮应收到回填后的完整消息"

    # 两轮 usage 合并
    assert result.usage["prompt_tokens"] == 80
    assert result.usage["completion_tokens"] == 30
    assert result.usage["total_tokens"] == 110
    print(f"  {PASS} 2 次 LLM 调用，tool 信封回填 call_1，usage 合并 total=110")


def test_parallel_tool_calls():
    """同一决策轮多个 tool_calls：逐条执行、id 一一对应。"""
    print("\n=== 2. 同轮多工具调用 ===")
    decision = SimpleNamespace(
        content=None,
        tool_calls=[
            make_tc("call_a", "get_order_status", '{"order_id":"A1001"}'),
            make_tc("call_b", "get_order_status", '{"order_id":"A1003"}'),
        ],
    )
    final = SimpleNamespace(content="A1001 已发货；A1003 已签收。", tool_calls=None)
    client, calls = make_client([(decision, None), (final, None)])

    result = asyncio.run(run_step(client, "帮我查 A1001 和 A1003", registry=REGISTRY))
    assert [r.tool for r in result.tool_calls] == ["get_order_status", "get_order_status"]
    assert [json.loads(r.result)["data"]["order_id"] for r in result.tool_calls] == ["A1001", "A1003"]
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_a", "call_b"]
    assert result.usage == {}, "两轮 usage 均为空时不应造出假数据"
    print(f"  {PASS} 两条 tool_calls 分别执行并按 id 顺序回填")


def test_tool_failure_self_correction():
    """工具失败不抛异常：错误信封回填，模型看到错误后修正回答。"""
    print("\n=== 3. 工具失败与自我修正 ===")
    decision = SimpleNamespace(
        content=None,
        tool_calls=[
            make_tc("call_x", "hallucinated_tool", "{}"),
            make_tc("call_y", "get_order_status", "{}"),
        ],
    )
    final = SimpleNamespace(
        content="抱歉，刚才查询缺少订单号，请提供形如 A1001 的订单号。", tool_calls=None
    )
    client, calls = make_client([(decision, None), (final, None)])

    result = asyncio.run(run_step(client, "查一下我的订单", registry=REGISTRY))
    assert result.finish_reason == "final"
    assert "订单号" in result.final_text
    codes = [(r.tool, r.ok, r.error) for r in result.tool_calls]
    assert codes == [
        ("hallucinated_tool", False, "UNKNOWN_TOOL"),
        ("get_order_status", False, "INVALID_ARGUMENTS"),
    ], codes

    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert json.loads(tool_msgs[0]["content"])["error"] == "UNKNOWN_TOOL"
    assert json.loads(tool_msgs[1]["content"])["error"] == "INVALID_ARGUMENTS"
    assert calls[1]["messages"] == result.messages
    print(f"  {PASS} UNKNOWN_TOOL / INVALID_ARGUMENTS 以信封回填，模型据此生成修正答复")


def test_no_tool_needed():
    """普通问题不触发工具：只调用 1 次 LLM，无 tool 消息。"""
    print("\n=== 4. 无需工具的分支 ===")
    decision = SimpleNamespace(content="你好，我是客服助手，有什么可以帮你？", tool_calls=None)
    client, calls = make_client([(decision, make_usage(15, 8))])

    result = asyncio.run(run_step(client, "你好", registry=REGISTRY))
    assert len(calls) == 1, "未触发工具时不应有第二轮生成调用"
    assert result.finish_reason == "no_tool"
    assert result.final_text.startswith("你好")
    assert result.tool_calls == []
    assert all(m["role"] != "tool" for m in result.messages)
    assert result.usage["total_tokens"] == 23
    print(f"  {PASS} finish_reason=no_tool，仅 1 次 LLM 调用，无冗余回填")


def test_execute_tool_calls_direct():
    """_execute_tool_calls 作为可复用的执行器：记录耗时与结构化错误。"""
    print("\n=== 5. 执行器单元行为 ===")
    tcs = [
        make_tc("c1", "get_order_status", '{"order_id":"a1002"}'),
        make_tc("c2", "get_order_status", '{"order_id": 123}'),
    ]
    tool_msgs, records = _execute_tool_calls(REGISTRY, tcs, step=1)
    assert len(tool_msgs) == 2 and len(records) == 2
    assert records[0].ok and json.loads(records[0].result)["data"]["status"] == "待付款"
    assert not records[1].ok and records[1].error == "INVALID_ARGUMENTS"
    assert all(r.duration_ms >= 0 for r in records)
    print(f"  {PASS} 执行器统一返回 (tool 消息, 记录)，耗时与错误码齐全")


def test_real_step_if_key():
    """有 key 时真实 DeepSeek 单步验证：查订单并给出答复。"""
    print("\n=== 6. 真实 DeepSeek 单步场景 ===")
    if not llm_client.has_api_key():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    result = asyncio.run(
        run_step_real("查一下订单 A1001 到哪了？", registry=REGISTRY, persona="support")
    )
    assert result.tool_calls, f"真实模型未调用工具，finish_reason={result.finish_reason}"
    assert result.tool_calls[0].tool == "get_order_status" and result.tool_calls[0].ok
    assert "已发货" in result.final_text or "2026-12-27" in result.final_text, result.final_text
    print(f"      工具：{result.tool_calls[0].tool}({result.tool_calls[0].arguments}) "
          f"ok={result.tool_calls[0].ok} {result.tool_calls[0].duration_ms}ms")
    print(f"      答复：{result.final_text}")
    print(f"      usage：{result.usage}")
    print(f"  {PASS} 真实模型单步：决策→查单→回填→带数据答复")


def main():
    test_single_tool_step()
    test_parallel_tool_calls()
    test_tool_failure_self_correction()
    test_no_tool_needed()
    test_execute_tool_calls_direct()
    test_real_step_if_key()
    print("\nD30 全部验收通过 ✓")


if __name__ == "__main__":
    main()
