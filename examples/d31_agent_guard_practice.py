"""D31 验收：多步 ReAct 循环 + 终止保护（步数/重复/工具预算/超时/token 预算/降级）。

运行：
    .venv/Scripts/python.exe examples/d31_agent_guard_practice.py

1-7 项用假 SDK 验证全部护栏契约（不花 token）；第 8 项在有 DEEPSEEK_API_KEY 时真跑一次。
"""

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm_client  # noqa: E402
from app.agent.registry import ToolRegistry, ToolSpec  # noqa: E402
from app.agent.runner import (  # noqa: E402
    FALLBACK_TEXT,
    GuardConfig,
    run_agent,
    run_agent_real,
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
    """假 SDK：按顺序返回 (assistant_message, usage)，记录每次 create 的入参快照。"""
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


def make_test_registry() -> tuple[ToolRegistry, dict[str, int]]:
    """独立测试注册中心：echo（计数）、slow（超时用）。"""
    registry = ToolRegistry()
    counts = {"echo": 0, "slow": 0}

    def echo(args: dict) -> dict:
        counts["echo"] += 1
        return {"echo": args.get("text")}

    def slow(_args: dict) -> dict:
        counts["slow"] += 1
        time.sleep(0.3)
        return {"done": True}

    registry.register(
        ToolSpec(
            name="echo",
            description="回显文本",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=echo,
        )
    )
    registry.register(
        ToolSpec(
            name="slow",
            description="慢工具（用于超时测试）",
            parameters={"type": "object", "properties": {}},
            handler=slow,
            timeout=5.0,
        )
    )
    return registry, counts


def test_multi_step_success():
    """两步不同参数的工具调用 + 第三步自然收尾。"""
    print("=== 1. 多步链路（自然收尾）===")
    responses = [
        (tool_decision(make_tc("c1", "get_order_status", '{"order_id":"A1001"}')), make_usage(30, 10)),
        (tool_decision(make_tc("c2", "get_order_status", '{"order_id":"A1002"}')), make_usage(40, 10)),
        (text_reply("A1001 已发货；A1002 待付款。"), make_usage(50, 20)),
    ]
    client, calls = make_client(responses)

    result = asyncio.run(run_agent(client, "查 A1001 和 A1002", registry=REGISTRY))
    assert result.finish_reason == "final", result.finish_reason
    assert result.steps == 3 and result.llm_calls == 3
    assert [r.step for r in result.tool_calls] == [1, 2]
    assert [json.loads(r.result)["data"]["order_id"] for r in result.tool_calls] == ["A1001", "A1002"]
    assert all(r.ok for r in result.tool_calls)
    assert result.final_text == "A1001 已发货；A1002 待付款。"
    assert len(calls) == 3 and all("tools" in c for c in calls), "决策轮都应带 tools"
    assert result.usage["total_tokens"] == 160
    print(f"  {PASS} steps=3 llm_calls=3，记录按 step 递增，usage 合并 total=160")


def test_max_steps_forced_final():
    """模型一直要调工具：步数用完，强制不带 tools 生成最终答复。"""
    print("\n=== 2. max_steps 护栏 ===")
    registry, counts = make_test_registry()
    responses = [
        (tool_decision(make_tc("c1", "echo", '{"text":"a"}')), None),
        (tool_decision(make_tc("c2", "echo", '{"text":"b"}')), None),
        (text_reply("基于两次查询的汇总答复"), None),  # 强制收尾调用
    ]
    client, calls = make_client(responses)
    guard = GuardConfig(max_steps=2, max_llm_calls=5)

    result = asyncio.run(run_agent(client, "跑一下", registry=registry, guard=guard))
    assert result.finish_reason == "max_steps", result.finish_reason
    assert result.steps == 2 and result.llm_calls == 3
    assert counts["echo"] == 2
    assert len(calls) == 3
    assert "tools" not in calls[2], "强制收尾轮绝不能带 tools"
    assert result.messages == calls[2]["messages"], "收尾轮应拿到全部观察"
    assert result.final_text == "基于两次查询的汇总答复"
    print(f"  {PASS} 第 2 步后仍要调工具 → 强制收尾（无 tools），finish_reason=max_steps")


def test_repeat_tool_detection():
    """相同工具 + 等价参数（键序/空白不同）再次出现：拦截并回填 DUPLICATE_CALL。"""
    print("\n=== 3. 重复调用检测 ===")
    registry, counts = make_test_registry()
    responses = [
        (tool_decision(make_tc("c1", "echo", '{"text":"same"}')), None),
        (tool_decision(make_tc("c2", "echo", '{"text": "same"}')), None),  # 等价参数
        (text_reply("基于已有结果：same"), None),
    ]
    client, calls = make_client(responses)

    result = asyncio.run(run_agent(client, "重复调用测试", registry=registry))
    assert result.finish_reason == "repeat_tool", result.finish_reason
    assert counts["echo"] == 1, "重复调用绝不能再执行 handler"
    assert result.steps == 2 and result.llm_calls == 3
    first, second = result.tool_calls
    assert first.ok is True and first.step == 1
    assert second.ok is False and second.error == "DUPLICATE_CALL"
    assert second.duration_ms == 0.0 and second.step == 2
    dup_msgs = [m for m in result.messages if m["role"] == "tool" and m["tool_call_id"] == "c2"]
    assert len(dup_msgs) == 1
    assert json.loads(dup_msgs[0]["content"])["error"] == "DUPLICATE_CALL"
    assert "tools" not in calls[2]
    assert result.final_text == "基于已有结果：same"
    print(f"  {PASS} 等价参数判重成功，handler 只执行 1 次，重复项信封回填后强制收尾")


def test_tool_timeout_guard():
    """单次工具超时：返回 TIMEOUT 信封，循环继续，模型可继续作答。"""
    print("\n=== 4. 工具超时护栏 ===")
    registry, counts = make_test_registry()
    responses = [
        (tool_decision(make_tc("c1", "slow", "{}")), None),
        (text_reply("查询超时了，请稍后再试。"), None),
    ]
    client, calls = make_client(responses)
    guard = GuardConfig(tool_timeout=0.05)

    started = time.perf_counter()
    result = asyncio.run(run_agent(client, "慢查询", registry=registry, guard=guard))
    elapsed = time.perf_counter() - started
    assert result.finish_reason == "final" and result.steps == 2
    rec = result.tool_calls[0]
    assert rec.ok is False and rec.error == "TIMEOUT"
    assert elapsed < 0.25, f"超时护栏失效，耗时 {elapsed:.3f}s"
    assert "tools" in calls[1], "超时后仍应该继续下一轮决策，而不是直接结束"
    assert counts["slow"] == 1
    print(f"  {PASS} 0.05s 超时返回 TIMEOUT 信封（总耗时 {elapsed * 1000:.0f}ms），模型继续作答")


def test_invalid_then_corrected():
    """多步内自我修正：第一步参数非法 → 第二步修正参数成功 → 自然收尾。"""
    print("\n=== 5. 多步内自我修正 ===")
    registry, counts = make_test_registry()
    responses = [
        (tool_decision(make_tc("c1", "echo", "{}")), None),  # 缺 text
        (tool_decision(make_tc("c2", "echo", '{"text":"fixed"}')), None),
        (text_reply("修正参数后查询成功。"), None),
    ]
    client, calls = make_client(responses)

    result = asyncio.run(run_agent(client, "修正测试", registry=registry))
    assert result.finish_reason == "final" and result.steps == 3
    assert [(r.step, r.ok, r.error) for r in result.tool_calls] == [
        (1, False, "INVALID_ARGUMENTS"),
        (2, True, None),
    ]
    assert counts["echo"] == 1, "非法参数不应触达 handler"
    assert json.loads(result.tool_calls[1].result)["data"]["echo"] == "fixed"
    print(f"  {PASS} 非法参数信封回填 → 下一步修正成功，handler 仅被调用 1 次")


def test_tool_budget_same_turn():
    """同一决策轮工具调用超上限：超出项回填 TOOL_BUDGET_EXCEEDED 并强制收尾。"""
    print("\n=== 6. 单轮工具预算 ===")
    registry, counts = make_test_registry()
    responses = [
        (
            tool_decision(
                make_tc("c1", "echo", '{"text":"1"}'),
                make_tc("c2", "echo", '{"text":"2"}'),
            ),
            None,
        ),
        (text_reply("只查到一个结果。"), None),
    ]
    client, calls = make_client(responses)
    guard = GuardConfig(max_tool_calls=1)

    result = asyncio.run(run_agent(client, "批量查询", registry=registry, guard=guard))
    assert result.finish_reason == "tool_budget", result.finish_reason
    assert counts["echo"] == 1
    assert [(r.ok, r.error) for r in result.tool_calls] == [
        (True, None),
        (False, "TOOL_BUDGET_EXCEEDED"),
    ]
    assert len(calls) == 2 and "tools" not in calls[1]
    print(f"  {PASS} 第 2 条同轮调用被预算拦截，强制收尾生成降级答复")


def test_token_and_llm_budget_fallback():
    """token 预算 / LLM 调用预算耗尽：不再调用 LLM，直接降级话术。"""
    print("\n=== 7. token 与 LLM 调用预算降级 ===")
    registry, counts = make_test_registry()

    # 7a. token 预算：首轮决策后累计 150 > 100，不再进入下一轮
    client, calls = make_client(
        [(tool_decision(make_tc("c1", "echo", '{"text":"x"}')), make_usage(100, 50))]
    )
    result = asyncio.run(
        run_agent(client, "token 预算", registry=registry, guard=GuardConfig(max_total_tokens=100))
    )
    assert result.finish_reason == "token_budget", result.finish_reason
    assert result.final_text == FALLBACK_TEXT
    assert result.steps == 1 and result.llm_calls == 1 and len(calls) == 1
    assert result.usage["total_tokens"] == 150

    # 7b. LLM 调用预算：max_llm_calls=1，执行完首轮工具后已无额度做收尾
    client2, calls2 = make_client(
        [(tool_decision(make_tc("c1", "echo", '{"text":"y"}')), make_usage(20, 5))]
    )
    result2 = asyncio.run(
        run_agent(
            client2,
            "llm 预算",
            registry=registry,
            guard=GuardConfig(max_llm_calls=1, max_total_tokens=0),
        )
    )
    assert result2.finish_reason == "llm_budget", result2.finish_reason
    assert result2.final_text == FALLBACK_TEXT
    assert result2.llm_calls == 1 and len(calls2) == 1
    assert len(result2.tool_calls) == 1 and result2.tool_calls[0].ok
    assert counts["echo"] == 2
    print(f"  {PASS} token_budget / llm_budget 均零额外调用，返回降级话术")


def test_real_multi_step_if_key():
    """有 key 时真实 DeepSeek 多步链路验证。"""
    print("\n=== 8. 真实 DeepSeek 多步场景 ===")
    if not llm_api_key_ready():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    result = asyncio.run(
        run_agent_real("查一下订单 A1001 到哪了？", registry=REGISTRY, persona="support")
    )
    assert result.final_text, "真实模型未给出答复"
    assert result.finish_reason in ("final", "no_tool"), result.finish_reason
    assert result.steps >= 1 and result.llm_calls >= 1
    assert result.usage.get("total_tokens", 0) > 0
    print(f"      finish_reason={result.finish_reason} steps={result.steps} llm_calls={result.llm_calls}")
    if result.tool_calls:
        print(f"      工具：{result.tool_calls[0].tool}({result.tool_calls[0].arguments}) "
              f"ok={result.tool_calls[0].ok}")
    print(f"      答复：{result.final_text}")
    print(f"      usage：{result.usage}")
    print(f"  {PASS} 真实模型多步链路正常收尾")


def llm_api_key_ready() -> bool:
    return llm_client.has_api_key()


def main():
    test_multi_step_success()
    test_max_steps_forced_final()
    test_repeat_tool_detection()
    test_tool_timeout_guard()
    test_invalid_then_corrected()
    test_tool_budget_same_turn()
    test_token_and_llm_budget_fallback()
    test_real_multi_step_if_key()
    print("\nD31 全部验收通过 ✓")


if __name__ == "__main__":
    main()
