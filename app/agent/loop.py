"""D30: Agent 单步 ReAct —— 决策（tool_calls）→ 执行 → 观察回填 → 最终答复。

与阶段 1 的 stream_chat_with_tools 的区别：
    - 阶段 1：工具分发写死在 llm_client 里，只调一轮工具就完事
    - D30：工具来自 ToolRegistry（schema 驱动），执行结果用安全信封回填，
      同时把每次工具调用沉淀成结构化的 ToolCallRecord（为 D31 多步循环、
      D33 Trace、D36 Evals 打底）

单步边界（为什么 D30 不做循环）：
    先把「一次工具调用 + 回填」的契约与错误处理测透；循环、步数上限、
    重复调用检测属于 D31 的护栏层，分层实现、分层验收。

关键契约：
    1. 决策轮与生成轮都必须带 thinking: disabled（D18 踩坑）
    2. 决策轮带 tools；生成轮不传 tools，避免模型再次进入工具分支
    3. 工具失败不抛异常：safe_call 返回 {"ok": false, "error": ...} 字符串，
       作为 role="tool" 的 content 回填，让模型看到错误并修正
    4. tool 消息的 tool_call_id 必须与 assistant.tool_calls[].id 一一对应
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from app.agent.registry import ToolRegistry
from app.llm_client import (
    DEEPSEEK_BASE_URL,
    LLM_REQUEST_TIMEOUT,
    THINKING_DISABLED,
    USAGE_KEYS,
    LLMError,
    _classify_sdk_error,
    _usage_to_dict,
)
from app.models import get_model
from app.prompts import build_messages


@dataclass(frozen=True)
class ToolCallRecord:
    """一次工具调用的结构化记录（D33 Trace 的最小单元）。"""

    step: int
    tool: str
    arguments: str
    result: str
    ok: bool
    error: str | None
    duration_ms: float


@dataclass(frozen=True)
class AgentResult:
    """ReAct 的结果：最终文本 + 工具调用记录 + 回填后的完整消息。

    D31 起增加 steps / llm_calls 两个可观测字段（有默认值），
    单步 run_step 与多步 run_agent 共用同一结果类型，便于 D33 Trace / D34 SSE 复用。
    """

    final_text: str
    finish_reason: str  # 单步："no_tool" | "final"；多步另见 runner.STOP_REASONS
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    steps: int = 1  # 决策轮数（模型思考了几轮）
    llm_calls: int = 0  # 实际 LLM 调用次数（决策轮 + 最终生成轮）


def create_client():
    """创建真实 DeepSeek 异步客户端（与 llm_client 同配置）。"""
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        timeout=LLM_REQUEST_TIMEOUT,
    )


def _dump_assistant_message(message: Any) -> dict[str, Any]:
    """把 SDK 的 assistant message 转成可回填的 dict（兼容假 SDK 对象）。"""
    if hasattr(message, "model_dump"):
        data = message.model_dump()
        if isinstance(data, dict):
            return data
    tool_calls = []
    for tc in getattr(message, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        tool_calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": getattr(fn, "name", ""),
                    "arguments": getattr(fn, "arguments", "{}"),
                },
            }
        )
    return {
        "role": "assistant",
        "content": getattr(message, "content", None) or "",
        "tool_calls": tool_calls,
    }


def _merge_usage(bucket: dict[str, int], usage: Any) -> None:
    """把一轮 LLM 调用的 usage 累加进 bucket。"""
    part = _usage_to_dict(usage)
    if not part:
        return
    for key in USAGE_KEYS:
        bucket[key] = bucket.get(key, 0) + int(part.get(key, 0) or 0)


def _parse_tool_calls(message: Any) -> list[Any]:
    return list(getattr(message, "tool_calls", None) or [])


async def decide(
    client: Any,
    messages: list[dict[str, Any]],
    *,
    registry: ToolRegistry,
    model: str = "deepseek-flash",
    temperature: float = 0.7,
) -> tuple[Any, Any]:
    """决策轮：非流式调用 LLM，带 tools schema，返回 (assistant_message, usage)。"""
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        tools=registry.schemas(),
        extra_body={"thinking": THINKING_DISABLED},
    )
    return resp.choices[0].message, getattr(resp, "usage", None)


async def generate_final(
    client: Any,
    messages: list[dict[str, Any]],
    *,
    model: str = "deepseek-flash",
    temperature: float = 0.7,
) -> tuple[str, Any]:
    """生成轮：不传 tools，模型只能基于工具观察结果组织最终答复。"""
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        extra_body={"thinking": THINKING_DISABLED},
    )
    content = resp.choices[0].message.content or ""
    return content, getattr(resp, "usage", None)


def _execute_tool_calls(
    registry: ToolRegistry,
    tool_calls: list[Any],
    *,
    step: int = 1,
    timeout: float | None = None,
) -> tuple[list[dict[str, str]], list[ToolCallRecord]]:
    """执行模型请求的全部工具调用，返回 (回填用的 tool 消息, 调用记录)。

    timeout 为空时使用工具自身默认超时（ToolSpec.timeout，D29 默认 2s）；
    多步循环（D31）可传入统一的 guard.tool_timeout 收紧单次工具耗时。
    """
    tool_messages: list[dict[str, str]] = []
    records: list[ToolCallRecord] = []
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", "") or ""
        arguments = getattr(fn, "arguments", "{}") or "{}"
        started = time.perf_counter()
        # safe_call 永不抛异常：成功/失败都是可回填给模型的 JSON 信封
        result = registry.safe_call(name, arguments, timeout=timeout)
        duration_ms = round((time.perf_counter() - started) * 1000, 3)

        try:
            envelope = json.loads(result)
        except ValueError:
            envelope = {}
        ok = bool(envelope.get("ok"))
        error = None if ok else str(envelope.get("error") or "UNKNOWN_ERROR")

        tool_messages.append(
            {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
        )
        records.append(
            ToolCallRecord(
                step=step,
                tool=name,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
                result=str(result),
                ok=ok,
                error=error,
                duration_ms=duration_ms,
            )
        )
    return tool_messages, records


def _classify_or_raise(exc: Exception) -> LLMError:
    from openai import APIError

    if isinstance(exc, APIError):
        return _classify_sdk_error(exc)
    return LLMError(f"Agent 决策失败：{exc}", retryable=False, original=exc)


async def run_step(
    client: Any,
    message: str,
    *,
    registry: ToolRegistry,
    persona: str = "support",
    history: list[dict[str, str]] | None = None,
    context: str | None = None,
    model: str = "fast",
    temperature: float = 0.7,
) -> AgentResult:
    """执行一次单步 ReAct：决策 →（如需）执行工具并回填 → 生成最终答复。

    client 由调用方注入，便于用假 SDK 做离线契约测试；真实场景用
    create_client() 或 run_step_real()。
    """
    messages = build_messages(message, persona=persona, history=history, context=context)
    model_name = get_model(model)
    usage: dict[str, int] = {}

    try:
        assistant_msg, usage1 = await decide(
            client, messages, registry=registry, model=model_name, temperature=temperature
        )
        _merge_usage(usage, usage1)
        tool_calls = _parse_tool_calls(assistant_msg)

        if not tool_calls:
            return AgentResult(
                final_text=getattr(assistant_msg, "content", None) or "",
                finish_reason="no_tool",
                tool_calls=[],
                messages=messages,
                usage=usage,
                steps=1,
                llm_calls=1,
            )

        messages.append(_dump_assistant_message(assistant_msg))
        tool_messages, records = _execute_tool_calls(registry, tool_calls, step=1)
        messages.extend(tool_messages)

        final_text, usage2 = await generate_final(
            client, messages, model=model_name, temperature=temperature
        )
        _merge_usage(usage, usage2)
        return AgentResult(
            final_text=final_text,
            finish_reason="final",
            tool_calls=records,
            messages=messages,
            usage=usage,
            steps=1,
            llm_calls=2,
        )
    except LLMError:
        raise
    except Exception as exc:
        raise _classify_or_raise(exc) from exc


async def run_step_real(
    message: str,
    *,
    registry: ToolRegistry,
    persona: str = "support",
    history: list[dict[str, str]] | None = None,
    context: str | None = None,
    model: str = "fast",
    temperature: float = 0.7,
) -> AgentResult:
    """真实 DeepSeek 版单步 ReAct（需要 DEEPSEEK_API_KEY）。"""
    async with create_client() as client:
        return await run_step(
            client,
            message,
            registry=registry,
            persona=persona,
            history=history,
            context=context,
            model=model,
            temperature=temperature,
        )
