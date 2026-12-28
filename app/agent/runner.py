"""D31: 多步 ReAct 循环 + 终止保护（步数、重复调用、工具预算、token 预算、超时、降级）。

D30 的 run_step 只跑「一轮工具调用」，模型想连续查两次就没办法了。
D31 把循环补上，并且把「模型失控」的几种典型姿势逐个堵死：

    max_steps        模型一直要调工具、不肯收尾（无限循环烧钱）
    max_llm_calls    决策轮 + 生成轮的总 LLM 调用次数上限
    max_tool_calls   单次请求累计工具执行次数上限（防同轮刷一堆调用）
    max_repeat_calls 同一 (工具名, 归一化参数) 允许执行的次数（默认 1，第二次即拦）
    tool_timeout     单次工具执行超时（超时返回 TIMEOUT 信封，不中断整个 Agent）
    max_total_tokens 累计 token 预算；超额后不再调用 LLM，直接走降级话术

终止原因 finish_reason：
    no_tool        第一步模型就没调工具，直接作答
    final          模型在某一步不再调工具，自然收尾（或多步后正常生成最终答复）
    max_steps      步数用完，强制不带 tools 生成最终答复
    repeat_tool    检测到重复调用，拦下重复项并强制生成最终答复
    tool_budget    工具执行次数超限，超出项返回 TOOL_BUDGET_EXCEEDED 信封并强制生成
    llm_budget     LLM 调用次数已达上限，不再调用，走降级话术
    token_budget   累计 token 达预算上限，不再调用，走降级话术

设计要点：
    1. 护栏拦截不抛异常——回填结构化错误信封（DUPLICATE_CALL / TOOL_BUDGET_EXCEEDED），
       让模型看到原因后基于已有观察作答，用户体验是"降级但可用"而不是报错。
    2. 强制生成轮（_force_final）永远不带 tools，杜绝模型继续进入工具分支。
    3. 所有步数、调用次数、usage 都进入 AgentResult，供 D33 Trace 与 D36 Evals 断言。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from app.agent.loop import (
    AgentResult,
    ToolCallRecord,
    _dump_assistant_message,
    _execute_tool_calls,
    _merge_usage,
    _parse_tool_calls,
    create_client,
    decide,
    generate_final,
    _classify_or_raise,
)
from app.agent.registry import ToolRegistry
from app.llm_client import LLMError
from app.models import get_model
from app.prompts import build_messages

FALLBACK_TEXT = "抱歉，本次请求的处理步骤或额度已超出上限，已中止。请把问题拆小一些后重试。"


@dataclass(frozen=True)
class GuardConfig:
    """终止护栏配置：全部有保守默认值，调用方按需收紧/放宽。"""

    max_steps: int = 4
    max_llm_calls: int = 6
    max_tool_calls: int = 8
    max_repeat_calls: int = 1  # 同 (工具, 参数) 最多执行 1 次，第 2 次即判重复
    tool_timeout: float = 2.0
    max_total_tokens: int = 20000  # <=0 表示不限制 token


def _canonical_arguments(arguments: object) -> str:
    """把工具参数归一化成可比较的字符串：JSON 解析后键排序、去空白。

    这样 '{"order_id": "A1001"}' 与 '{"order_id":"A1001"}' 视为同一次调用；
    解析失败则退回原始字符串的 strip 形式（非法参数由注册中心返回 INVALID_ARGUMENTS）。
    """
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    text = str(arguments or "")
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return text.strip()
    if isinstance(parsed, dict):
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text.strip()


def _guard_envelope(tool: str, code: str, message: str) -> str:
    """护栏拦截时回填给模型的错误信封，格式与注册中心 ToolError.to_dict 一致。"""
    return json.dumps(
        {"ok": False, "tool": tool, "error": code, "message": message},
        ensure_ascii=False,
    )


async def _force_final(
    client,
    messages,
    *,
    model_name: str,
    temperature: float,
    usage: dict[str, int],
    llm_calls: int,
    guard: GuardConfig,
) -> tuple[str, int]:
    """护栏触发后的强制收尾：预算允许时做一次不带 tools 的生成，否则走降级话术。"""
    tokens = usage.get("total_tokens", 0)
    token_ok = guard.max_total_tokens <= 0 or tokens < guard.max_total_tokens
    if llm_calls >= guard.max_llm_calls or not token_ok:
        return FALLBACK_TEXT, llm_calls
    text, usage_part = await generate_final(
        client, messages, model=model_name, temperature=temperature
    )
    _merge_usage(usage, usage_part)
    return (text or FALLBACK_TEXT), llm_calls + 1


async def run_agent(
    client,
    message: str,
    *,
    registry: ToolRegistry,
    persona: str = "support",
    history: list[dict[str, str]] | None = None,
    context: str | None = None,
    model: str = "fast",
    temperature: float = 0.7,
    guard: GuardConfig | None = None,
) -> AgentResult:
    """执行多步 ReAct：决策 →（护栏检查）执行并回填 → 再决策 … → 最终答复。

    client 由调用方注入（假 SDK 做离线契约测试；真实场景见 run_agent_real）。
    """
    guard = guard or GuardConfig()
    messages = build_messages(message, persona=persona, history=history, context=context)
    model_name = get_model(model)
    usage: dict[str, int] = {}
    records: list[ToolCallRecord] = []
    seen: dict[tuple[str, str], int] = {}  # (工具名, 归一化参数) -> 已执行次数
    tool_count = 0
    llm_calls = 0
    step = 0
    finish_reason = "final"
    final_text = ""

    def token_exceeded() -> bool:
        return (
            guard.max_total_tokens > 0
            and usage.get("total_tokens", 0) >= guard.max_total_tokens
        )

    try:
        while True:
            # ---- 进入下一轮决策前的预算护栏 ----
            if step >= guard.max_steps:
                finish_reason = "max_steps"
                break
            if llm_calls >= guard.max_llm_calls:
                finish_reason = "llm_budget"
                break
            if token_exceeded():
                finish_reason = "token_budget"
                break

            # ---- 决策轮：带 tools，不做流式 ----
            step += 1
            assistant_msg, usage_part = await decide(
                client,
                messages,
                registry=registry,
                model=model_name,
                temperature=temperature,
            )
            llm_calls += 1
            _merge_usage(usage, usage_part)
            tool_calls = _parse_tool_calls(assistant_msg)

            if not tool_calls:
                final_text = getattr(assistant_msg, "content", None) or ""
                finish_reason = "no_tool" if step == 1 else "final"
                break

            # ---- 工具执行：逐条过护栏，失败/拦截都回填结构化信封 ----
            messages.append(_dump_assistant_message(assistant_msg))
            guard_reason: str | None = None

            for tc in tool_calls:
                fn = getattr(tc, "function", None)
                name = getattr(fn, "name", "") or ""
                arguments = getattr(fn, "arguments", "{}") or "{}"
                key = (name, _canonical_arguments(arguments))
                arg_text = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False)
                )

                if seen.get(key, 0) >= guard.max_repeat_calls:
                    envelope = _guard_envelope(
                        name,
                        "DUPLICATE_CALL",
                        f"重复调用：{name} 使用相同参数已执行过，请直接基于已有结果作答，不要重复调用",
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": envelope}
                    )
                    records.append(
                        ToolCallRecord(
                            step=step,
                            tool=name,
                            arguments=arg_text,
                            result=envelope,
                            ok=False,
                            error="DUPLICATE_CALL",
                            duration_ms=0.0,
                        )
                    )
                    guard_reason = guard_reason or "repeat_tool"
                    continue

                if tool_count >= guard.max_tool_calls:
                    envelope = _guard_envelope(
                        name,
                        "TOOL_BUDGET_EXCEEDED",
                        f"工具调用次数已达上限 {guard.max_tool_calls}，请基于已有结果作答",
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": envelope}
                    )
                    records.append(
                        ToolCallRecord(
                            step=step,
                            tool=name,
                            arguments=arg_text,
                            result=envelope,
                            ok=False,
                            error="TOOL_BUDGET_EXCEEDED",
                            duration_ms=0.0,
                        )
                    )
                    guard_reason = guard_reason or "tool_budget"
                    continue

                seen[key] = seen.get(key, 0) + 1
                tool_count += 1
                tool_msgs, recs = _execute_tool_calls(
                    registry, [tc], step=step, timeout=guard.tool_timeout
                )
                messages.extend(tool_msgs)
                records.extend(recs)

            if guard_reason:
                finish_reason = guard_reason
                break

        # ---- 收尾：自然结束的 no_tool/final 不需要再调；护栏触发的强制生成 ----
        if finish_reason in ("max_steps", "repeat_tool", "tool_budget"):
            final_text, llm_calls = await _force_final(
                client,
                messages,
                model_name=model_name,
                temperature=temperature,
                usage=usage,
                llm_calls=llm_calls,
                guard=guard,
            )
        elif finish_reason in ("llm_budget", "token_budget"):
            final_text = FALLBACK_TEXT

        return AgentResult(
            final_text=final_text,
            finish_reason=finish_reason,
            tool_calls=records,
            messages=messages,
            usage=usage,
            steps=step,
            llm_calls=llm_calls,
        )
    except LLMError:
        raise
    except Exception as exc:
        raise _classify_or_raise(exc) from exc


async def run_agent_real(
    message: str,
    *,
    registry: ToolRegistry,
    persona: str = "support",
    history: list[dict[str, str]] | None = None,
    context: str | None = None,
    model: str = "fast",
    temperature: float = 0.7,
    guard: GuardConfig | None = None,
) -> AgentResult:
    """真实 DeepSeek 版多步 ReAct（需要 DEEPSEEK_API_KEY）。"""
    async with create_client() as client:
        return await run_agent(
            client,
            message,
            registry=registry,
            persona=persona,
            history=history,
            context=context,
            model=model,
            temperature=temperature,
            guard=guard,
        )
