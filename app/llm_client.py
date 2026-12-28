"""D15-D16: LLM 客户端封装 —— 统一接口屏蔽"真实 API / 模拟流"的差异。

设计目标（阶段 1 的核心工程模式）：
    上层代码（main.py 的 SSE 外壳）只认一个函数 stream_chat(message, temperature)，
    它 yield 出字符串 token。至于 token 来自 DeepSeek 真模型还是本地模拟，
    上层完全不关心 —— 这就是"面向接口编程"。

两种模式自动切换：
    - 环境变量 DEEPSEEK_API_KEY 存在  → 调真实 DeepSeek API（deepseek-flash）
    - 不存在                          → 降级到本地模拟流

D16 新增：错误分类 + 重试
    - 把 SDK 异常归类成 LLMError（可重试 / 不可重试）
    - 只对"值得重试"的错误（超时、5xx、429）在【建连阶段】做指数退避
    - 参数错误(401/400)重试也没用，直接放弃
"""

import asyncio
import os
from collections.abc import AsyncIterator

from app.logging_config import get_logger
from app.models import get_model  # D20-1: 模型别名 → 真实模型名
from app.prompts import build_messages, get_template  # D17: Prompt 模板
from app.tools import TOOLS, execute_tool  # D20-3: 客服工具集

logger = get_logger("app.llm_client")

# ---------------------------------------------------------------------------
# DeepSeek 配置：从官方文档核对（2026-12）
# base_url 固定，模型名 deepseek-flash / deepseek-v4-pro
# ---------------------------------------------------------------------------
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"

# D17: SYSTEM_PROMPT 已移到 app/prompts.py 的 PROMPTS 注册表里。
# 保留这个常量名是为了兼容——get_template("default").system 就是它的新家。
DEFAULT_SYSTEM_PROMPT = get_template("default").system

# 思考模式默认开启会先吐 reasoning_content（可能几秒才有正文）。
# 聊天场景首字延迟敏感，这里显式关闭，让正文立刻开始流式返回。
THINKING_DISABLED = {"type": "disabled"}

LLM_REQUEST_TIMEOUT = 30.0  # 单次 API 调用超时（秒）


class LLMError(Exception):
    """LLM 调用失败的统一异常。

    retryable 标记这个错误是否值得重试：
    - True  ：网络超时、服务端 5xx、限流 429 —— 稍后重试可能成功
    - False ：鉴权失败 401、参数错误 400 —— 重试一百次也没用
    """

    def __init__(self, message: str, *, retryable: bool, original: Exception | None = None):
        self.message = message
        self.retryable = retryable
        self.original = original
        super().__init__(message)


def has_api_key() -> bool:
    """是否配置了真实 API key。密钥不打印、不落日志，只判断存在性。"""
    return bool(os.environ.get("DEEPSEEK_API_KEY"))


def _classify_sdk_error(exc: Exception) -> LLMError:
    """把 OpenAI SDK 的异常归类成 LLMError，判断是否值得重试。

    SDK 异常层次（常见）：
    - APITimeoutError / APIConnectionError → 网络问题，值得重试
    - RateLimitError (429)                → 限流，值得重试
    - InternalServerError (5xx)           → 服务端临时故障，值得重试
    - AuthenticationError (401)           → key 错误，重试无用
    - BadRequestError (400)               → 参数错误，重试无用
    """
    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            AuthenticationError,
            BadRequestError,
            InternalServerError,
            RateLimitError,
        )

        if isinstance(exc, (APITimeoutError, APIConnectionError)):
            return LLMError(f"网络超时或连接失败：{exc}", retryable=True, original=exc)
        if isinstance(exc, RateLimitError):
            return LLMError("DeepSeek API 限流，请稍后重试", retryable=True, original=exc)
        if isinstance(exc, InternalServerError):
            return LLMError("DeepSeek 服务暂时不可用", retryable=True, original=exc)
        if isinstance(exc, AuthenticationError):
            return LLMError("API key 无效或已过期", retryable=False, original=exc)
        if isinstance(exc, BadRequestError):
            return LLMError(f"请求参数错误：{exc}", retryable=False, original=exc)
    except ImportError:
        pass  # SDK 没装时走通用兜底

    return LLMError(f"LLM 调用失败：{exc}", retryable=False, original=exc)


async def _mock_stream(message: str, temperature: float) -> AsyncIterator[str]:
    """本地模拟流：接口形态和真实版一致（按 chunk yield），用于无 key 时跑通链路。

    刻意模拟真实模型的 chunk 粒度：按 2 个字一组返回，而非严格一个字一个字——
    真实 LLM 的 token 可能是一个字、一个词，前端必须能处理任意粒度的 chunk。
    """
    reply = f"你说的是「{message}」，这是一段模拟的流式回复（配置 DEEPSEEK_API_KEY 后切换为真实模型）。"
    for i in range(0, len(reply), 2):
        yield reply[i : i + 2]
        await asyncio.sleep(0.12)


async def _open_stream(
    message: str,
    temperature: float,
    persona: str = "default",
    history: list[dict[str, str]] | None = None,
    model: str = "fast",  # D20-1: 模型别名
    context: str | None = None,  # D25: RAG 资料块
):
    """建立到 DeepSeek 的流式连接（这一步失败才重试）。

    返回 SDK 的异步流迭代器。注意：真正的网络请求在迭代时才发生，
    所以这里的 try 只能捕获"建连参数"错误。迭代阶段的错误在 _real_stream 处理。

    D17 改动：messages 不再硬编码，交给 build_messages() 组装——
    它会按 system → few-shot 样例 → 历史 → 本轮输入 的顺序拼好数组。
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        timeout=LLM_REQUEST_TIMEOUT,
    )
    messages = build_messages(message, persona=persona, history=history, context=context)
    stream = await client.chat.completions.create(
        model=get_model(model),  # D20-1: 别名 → 真实模型名
        messages=messages,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},  # D19b: 让末块携带 usage 明细
        extra_body={"thinking": THINKING_DISABLED},
    )
    return client, stream


async def _real_stream(
    message: str,
    temperature: float,
    persona: str = "default",
    history: list[dict[str, str]] | None = None,
    usage_sink: dict | None = None,  # D19b: 可选容器，流结束时把 usage 写进来
    model: str = "fast",  # D20-1: 模型别名
    context: str | None = None,  # D25: RAG 资料块
) -> AsyncIterator[str]:
    """真实流式调用：边生成边 yield（保持实时性）+ 建连阶段重试。

    重试策略的关键取舍：
    - 只在【建连失败】时重试（此时还没吐出任何 token，重试安全）
    - 一旦开始 yield token，就不再重试——因为流式中途失败时，已经发出去的
      token 收不回来，重来一遍会让用户看到重复内容。中途失败通过异常上抛，
      由 SSE 层发一个 [ERROR] 事件告知客户端。

    这才是对的做法：牺牲"流式途中失败自动续传"（协议层很难），保住实时性。
    """
    last_error: LLMError | None = None
    for attempt in range(1, 4):  # 最多 3 次
        client = None
        try:
            client, stream = await _open_stream(message, temperature, persona, history, model, context)
            async with client:
                async for chunk in stream:
                    # D19b: 捕获末块 usage 并写进 usage_sink（转成纯 dict，与 SDK 解耦）
                    # chunk.usage 只在最后一块非 None；usage_sink 在旧调用中可能是 None
                    if usage_sink is not None and chunk.usage is not None:
                        usage_sink["usage"] = {
                            "prompt_tokens": getattr(chunk.usage, "prompt_tokens", 0),
                            "completion_tokens": getattr(chunk.usage, "completion_tokens", 0),
                            "total_tokens": getattr(chunk.usage, "total_tokens", 0),
                            "prompt_cache_hit_tokens": getattr(
                                chunk.usage, "prompt_cache_hit_tokens", 0
                            ) or 0,
                            "prompt_cache_miss_tokens": getattr(
                                chunk.usage, "prompt_cache_miss_tokens", 0
                            ) or 0,
                        }
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield delta.content
            return  # 流正常结束
        except Exception as exc:
            from openai import APIError

            last_error = (
                _classify_sdk_error(exc) if isinstance(exc, APIError)
                else LLMError(f"LLM 调用失败：{exc}", retryable=False, original=exc)
            )
            logger.warning(
                "LLM 调用第 %d/3 次失败（retryable=%s）：%s",
                attempt,
                last_error.retryable,
                last_error.message,
            )
            if not last_error.retryable or attempt == 3:
                raise last_error
            # 指数退避：1s → 2s，和 D11 同款策略
            await asyncio.sleep(2 ** (attempt - 1))


async def stream_chat(
    message: str,
    temperature: float = 0.7,
    force_mock: bool = False,
    persona: str = "default",
    history: list[dict[str, str]] | None = None,
    usage_sink: dict | None = None,  # D19b: 可选容器，流结束时把 usage 写进来
    model: str = "fast",  # D20-1: 模型别名，见 app.models
    context: str | None = None,  # D25: RAG 资料块
) -> AsyncIterator[str]:
    """统一入口：根据是否有 key 选择真实/模拟流。

    force_mock=True 用于测试时强制走模拟流（不依赖网络、不花 token）。
    persona   D17: Prompt 模板名（default/concise/teacher/classifier），见 app.prompts
    history   D17: 可选的多轮对话历史，形如 [{"role":"user","content":"..."}, ...]

    向后兼容：前两个参数（message, temperature）保持原样，旧调用方式完全不受影响。
    persona/history 都有默认值，不传就是 D15/D16 的原始行为。
    """
    use_mock = force_mock or not has_api_key()
    mode = "模拟" if use_mock else "真实 DeepSeek"
    logger.info(
        "stream_chat 使用 %s 模式，temperature=%.2f，persona=%s",
        mode, temperature, persona,
    )

    if use_mock:
        stream: AsyncIterator[str] = _mock_stream(message, temperature)
    else:
        stream = _real_stream(message, temperature, persona, history, usage_sink, model, context)
    async for token in stream:
        yield token


# ---------------------------------------------------------------------------
# D20-3: 工具调用 + 流式生成（客服机器人）
# ---------------------------------------------------------------------------
USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)


def _usage_to_dict(usage) -> dict[str, int] | None:
    """把 SDK usage 对象或 dict 统一转成纯 dict（不依赖 openai 类型）。"""
    if usage is None:
        return None
    if isinstance(usage, dict):
        return {k: (usage.get(k) or 0) for k in USAGE_KEYS}
    return {k: (getattr(usage, k, 0) or 0) for k in USAGE_KEYS}


async def stream_chat_with_tools(
    message: str,
    temperature: float = 0.7,
    persona: str = "support",
    history: list[dict[str, str]] | None = None,
    usage_sink: dict | None = None,
    model: str = "fast",
    context: str | None = None,  # D25: RAG 资料块
) -> AsyncIterator[str]:
    """两阶段工具调用 + 流式最终答复（D20-3）。

    为什么第 1 轮不走流式？
        流式下 tool_calls.arguments 是分片到达的，要增量拼 JSON，复杂度高；
        工程上更稳的做法是"探测轮非流式决策 → 执行工具 → 生成轮流式输出"：
        只有真正需要调工具时才多一次非流式往返，普通聊天仍保持原有纯流式链路。

    关键约束（D18 踩过的坑）：
        两轮都必须传 thinking: disabled，否则第 2 轮报 400
        "The reasoning_content in the thinking mode must be passed back"。
        第 2 轮不再传 tools，避免模型又想调工具形成死循环。

    不做重试的原因：
        工具可能有写操作/副作用，盲目重试会造成重复执行；
        异常统一归类成 LLMError，由 SSE 层发 [ERROR] 事件告知客户端。
    """
    from openai import APIError, AsyncOpenAI

    usage_parts: list[dict[str, int] | None] = []
    try:
        async with AsyncOpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=DEEPSEEK_BASE_URL,
            timeout=LLM_REQUEST_TIMEOUT,
        ) as client:
            messages = build_messages(message, persona=persona, history=history, context=context)
            model_name = get_model(model)

            # 第 1 轮：非流式，带 tools，让模型决定要不要查订单
            resp1 = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                tools=TOOLS,
                extra_body={"thinking": THINKING_DISABLED},
            )
            usage_parts.append(_usage_to_dict(resp1.usage))
            assistant_msg = resp1.choices[0].message

            if assistant_msg.tool_calls:
                messages.append(assistant_msg.model_dump())
                for tc in assistant_msg.tool_calls:
                    result = execute_tool(tc.function.name, tc.function.arguments)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,  # 必须对应 tool_call 的 id
                        "content": str(result),  # tool 消息 content 必须是字符串
                    })

                # 第 2 轮：流式生成最终答复（不传 tools，thinking 仍需 disabled）
                stream = await client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_body={"thinking": THINKING_DISABLED},
                )
                async for chunk in stream:
                    if chunk.usage is not None:
                        usage_parts.append(_usage_to_dict(chunk.usage))
                    if not chunk.choices:
                        continue
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            elif assistant_msg.content:
                # 模型没调用工具，直接输出第 1 轮的答案（SSE 允许任意粒度 chunk）
                yield assistant_msg.content

        # 合并两轮 usage，复用 D19b 的 usage_sink → [USAGE] 链路
        if usage_sink is not None and any(
            u and any(u.values()) for u in usage_parts
        ):
            usage_sink["usage"] = {
                k: sum((u[k] if u else 0) for u in usage_parts) for k in USAGE_KEYS
            }
    except Exception as exc:
        llm_err = (
            _classify_sdk_error(exc) if isinstance(exc, APIError)
            else LLMError(f"客服工具调用失败：{exc}", retryable=False, original=exc)
        )
        logger.warning("客服工具调用失败：%s", llm_err.message)
        raise llm_err
