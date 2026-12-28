"""FastAPI 应用入口。

阶段 0（D1-D14）已完成：健康检查、Pydantic 校验、SSE 流式、JWT 鉴权、
限流重试、统一错误码、访问日志、Locust 压测。

阶段 1（D15 起）：接入真实 LLM。
D15: 引入 app/llm_client.py，/chat/stream 的数据源从假流式换成 LLM 客户端
     （有 DEEPSEEK_API_KEY 走真实 DeepSeek，无 key 自动降级模拟流）。
     SSE 外壳（event_stream / StreamingResponse）保持不变。
D17: 引入 app/prompts.py，Prompt 从写死的字符串升级成可配置模板；
     ChatRequest 加 persona 字段，前端可切换 default/concise/teacher/classifier。
"""

from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from app import errors
from app.errors import AppError
from app.llm_client import (  # D15-D16/D20-3: LLM 客户端（真实/模拟自动切换 + 工具调用）
    LLMError,
    stream_chat,
    stream_chat_with_tools,
)
from app.logging_config import get_logger, setup_logging
from app.middleware import access_log_middleware
from app.models import list_model_aliases  # D20-1: 模型别名注册表
from app.prompts import list_personas  # D17: 可用 Prompt 模板列表
from app.rag.pipeline import get_index, retrieve_context  # D25: RAG 检索编排
from app.ratelimit import rate_limit_dependency  # D11: 限流依赖
from app.session import append_turn, get_history, get_or_create  # D20-2: 会话记忆
from app.usage import build_usage_event  # D19b: 用量事件格式化

# D12: 初始化日志配置
setup_logging()
logger = get_logger("app.main")

app = FastAPI(
    title="Stream Chat API",
    description="阶段 0 项目：从零搭建的流式聊天 API 服务",
    version="0.1.0",
)

# D12: 注册请求日志中间件，自动记录方法/路径/耗时/状态码并回传 X-Request-Id
app.add_middleware(BaseHTTPMiddleware, dispatch=access_log_middleware)

# D12: 注册全局异常处理器，把所有错误统一成信封格式
app.add_exception_handler(AppError, errors.app_error_handler)
app.add_exception_handler(RequestValidationError, errors.validation_error_handler)
app.add_exception_handler(StarletteHTTPException, errors.http_exception_handler)
app.add_exception_handler(Exception, errors.unhandled_error_handler)


# ---------------------------------------------------------------------------
# 模型定义（Pydantic）：声明数据的"形状"和校验规则
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    """健康检查响应体。"""

    status: str
    version: str


class ChatRequest(BaseModel):
    """聊天请求体。

    Field(...) 里的约束会在进入接口函数之前由 FastAPI 自动校验：
    - min_length / max_length：字符串长度
    - ge / le：数字的上下界（greater/less equal）
    - description：会显示在 /docs 文档里
    """

    message: str = Field(
        ...,                       # ... 表示必填
        min_length=1,              # 不能是空字符串
        max_length=1000,           # 最长 1000 字
        description="用户发送的消息",
    )
    temperature: float = Field(
        default=0.7,               # 默认值：不传时用 0.7
        ge=0.0,                    # 最小值 0
        le=2.0,                    # 最大值 2
        description="生成温度，越大越随机",
    )
    persona: str = Field(
        default="default",         # D17: 不传时用默认模板，保持旧行为
        max_length=32,
        description=f"Prompt 模板名，可选：{', '.join(list_personas())}",
    )
    model: str = Field(
        default="fast",            # D20-1: 不传时用快速档，保持旧行为
        max_length=32,
        description=f"模型别名，可选：{', '.join(list_model_aliases())}",
    )
    session_id: str | None = Field(
        default=None,              # D20-2: 不传则服务端新建会话，[META] 回传 id
        max_length=64,
        description="会话 ID，带上它可延续多轮对话记忆",
    )
    use_tools: bool = Field(
        default=False,             # D20-3: 开启后走两阶段工具调用（需真实 API key）
        description="是否启用客服工具调用（如查询订单状态）",
    )
    use_rag: bool = Field(
        default=False,             # D25: 默认关闭，保持历史行为与回归不变
        description="是否启用知识库检索增强（RAG），回答带 [1][2] 引用",
    )
    top_k: int = Field(
        default=3,                 # D25: 重排后注入 Prompt 的资料条数
        ge=1,
        le=10,
        description="RAG 注入的资料块数量（1~10）",
    )
    max_context_chars: int = Field(
        default=700,               # D27: 注入资料总字数预算，防止 prompt token 失控
        ge=100,
        le=4000,
        description="RAG 注入资料的总字数预算（100~4000）",
    )


class ChatResponse(BaseModel):
    """聊天响应体。

    这里先做"回显"骨架，D9 接入真实模型后替换 reply 的来源。
    """

    reply: str
    echo: str                      # 把用户原消息回显，方便验证参数传递
    temperature: float


# ---------------------------------------------------------------------------
# 依赖注入（Depends）：可复用的"前置处理"逻辑
# ---------------------------------------------------------------------------
def get_request_id(x_request_id: str | None = Query(default=None)) -> str:
    """从请求头/查询参数取 request id，供日志追踪使用。

    这是 Depends 的最小示例：FastAPI 会在调用接口前先执行它，
    把返回值注入到接口函数的参数里。真实项目里常用来做鉴权、取当前用户等。
    """
    return x_request_id or "no-request-id"


# ---------------------------------------------------------------------------
# D10: JWT 鉴权配置
# ---------------------------------------------------------------------------
SECRET_KEY = "d10-dev-secret-change-me-in-production"  # 生产环境必须从环境变量读
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# "假用户库"：教学用，密码明文写死。真实项目要用数据库 + 密码哈希（bcrypt）。
FAKE_USERS_DB = {
    "alice": {"password": "alice123"},
    "bob": {"password": "bob123"},
}

# OAuth2PasswordBearer：告诉 FastAPI 去哪找 token。
# 它会从请求头 Authorization: Bearer <token> 里提取字符串；
# 如果没带，自动返回 401，并且 /docs 的 Authorize 按钮会自动出现。
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")


class LoginRequest(BaseModel):
    """登录请求体。"""

    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")


class TokenResponse(BaseModel):
    """登录成功返回的令牌。"""

    access_token: str
    token_type: str = "bearer"


class User(BaseModel):
    """验签成功后注入到接口里的当前用户。"""

    username: str


def create_access_token(username: str, expires_delta: timedelta) -> str:
    """签发 JWT：把用户名和一个过期时间打包签名。"""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,                 # subject：这个 token 代表谁
        "iat": now,                      # issued at：签发时间
        "exp": now + expires_delta,      # expiration：过期时间，PyJWT 自动校验
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> dict:
    """验证 JWT：验签名 + 验过期。失败抛 jwt 异常。"""
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    """鉴权依赖：从请求头取 token → 验签 → 返回当前用户。

    这是 D8 的 Depends 机制的实战版：任何接口只要加上
    `user: User = Depends(get_current_user)` 参数，就自动被保护——
    token 缺失/伪造/过期时，这里直接抛 401，接口函数根本不会执行。

    注意异常必须是 HTTPException 且带 WWW-Authenticate 头，
    这样客户端才知道该用 Bearer 方式重发。
    """
    # D12: 用统一业务错误码，带 WWW-Authenticate 头（401 规范要求）
    bearer_header = {"WWW-Authenticate": "Bearer"}
    credentials_error = AppError(
        status_code=status.HTTP_401_UNAUTHORIZED,
        code=errors.CODE_TOKEN_INVALID,
        message="无效的登录凭据",
        headers=bearer_header,
    )
    try:
        payload = verify_token(token)
    except jwt.ExpiredSignatureError:
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=errors.CODE_TOKEN_EXPIRED,
            message="登录已过期，请重新登录",
            headers=bearer_header,
        )
    except jwt.InvalidTokenError:
        raise credentials_error

    username = payload.get("sub")
    if username not in FAKE_USERS_DB:
        raise credentials_error
    return User(username=username)


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """健康检查接口：确认服务存活与当前版本。"""
    return HealthResponse(status="ok", version=app.version)


@app.post("/login", response_model=TokenResponse, tags=["auth"])
async def login(credentials: LoginRequest) -> TokenResponse:
    """登录接口：核对账号密码，成功则签发 JWT。

    这是唯一"不需要带 token"就能访问的接口（否则你没法登录）。
    密码校验这里用明文比对，真实项目要用 bcrypt 等哈希算法 + 数据库。
    """
    user = FAKE_USERS_DB.get(credentials.username)
    if not user or user["password"] != credentials.password:
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=errors.CODE_BAD_CREDENTIALS,
            message="用户名或密码错误",
        )
    token = create_access_token(
        credentials.username,
        timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return TokenResponse(access_token=token, token_type="bearer")


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(
    payload: ChatRequest,                    # 请求体：Pydantic 模型，自动校验
    request_id: str = Depends(get_request_id),  # 依赖注入的 request id
) -> ChatResponse:
    """聊天接口骨架：校验参数后回显消息。

    暂时不做真实生成，reply 只是把消息拼一下。
    D9 会把它改成 SSE 流式输出。
    """
    return ChatResponse(
        reply=f"收到你的消息（request_id={request_id}）",
        echo=payload.message,
        temperature=payload.temperature,
    )


# ---------------------------------------------------------------------------
# D9 → D15: SSE 流式输出（数据源已换成 LLM 客户端，外壳不变）
# ---------------------------------------------------------------------------
async def event_stream(
    message: str,
    temperature: float,
    username: str,
    persona: str = "default",
    model: str = "fast",  # D20-1: 模型别名
    session_id: str | None = None,  # D20-2: 会话 ID
    use_tools: bool = False,  # D20-3: 是否启用工具调用
    use_rag: bool = False,  # D25: 是否启用 RAG
    top_k: int = 3,  # D25: 注入的资料块数量
    max_context_chars: int = 700,  # D27: 注入资料总字数预算
):
    """SSE 事件流生成器：把 token 包装成 SSE 协议格式。

    SSE 协议要点（D3 学过）：
    - 每条消息格式：data: 内容\\n\\n（两个换行结尾）
    - 结束信号：data: [DONE]\\n\\n
    - 响应头 Content-Type: text/event-stream（在接口里设置）

    D15 改动：正文数据源从 fake_token_stream 换成 llm_client.stream_chat。
    注意这一层完全不关心 token 来自真模型还是模拟流——它只负责"包装成 SSE"。
    这就是面向接口编程：换实现不动外壳，前端零改动。
    D20-2 改动：入口取/建会话历史，流正常结束后把本轮问答写回会话。
    """
    # D20-2: 会话必须在 [META] 之前准备好，这样客户端能拿到 session_id 用于下一轮
    sid = get_or_create(session_id)
    history = get_history(sid)

    # D25: 开启 RAG 且未显式指定 persona 时，自动切到 rag 模板；
    # [META] 回显的是最终生效的 persona
    if use_rag and persona == "default":
        persona = "rag"

    # D25: RAG 检索必须在 [META] 之前完成，这样客户端能第一时间拿到 rag_hits
    # use_rag=False 时零检索开销、rag_hits=0，历史行为完全不变
    rag_context = ""
    rag_hits = 0
    if use_rag:
        store, provider = get_index()
        ctx = retrieve_context(
            message, store, provider, top_k=top_k, max_chars=max_context_chars
        )
        rag_context, rag_hits = ctx.text, len(ctx.hits)

    # 先发一个"元数据"事件，带上当前用户和本次请求参数
    # （D10 username，D17 persona，D20-1 model，D20-2 session_id，
    #   D20-3 use_tools，D25 use_rag/rag_hits）
    yield (
        f"data: [META] user={username} temperature={temperature} "
        f"persona={persona} model={model} session_id={sid} "
        f"use_tools={int(use_tools)} use_rag={int(use_rag)} rag_hits={rag_hits}\n\n"
    )

    # D19b: 建一个空字典，让 stream_chat 在流结束时把 usage 写进来
    usage_sink: dict = {}
    # D20-2: 收集正文 token，仅在流正常结束时写回会话（中途失败不写半截回复）
    reply_parts: list[str] = []
    succeeded = False

    # 逐 token 推送正文：数据源是 LLM 客户端（有 key 真模型 / 无 key 模拟）
    # D16 关键：HTTP 200 已发出，无法改状态码——流内部错误只能用 SSE 事件告知客户端。
    # 用 [ERROR] 事件携带业务码和消息，前端读到后按错误处理，而不是当成正文显示。
    # D17: 把 persona 透传给 stream_chat，由它决定用哪个 Prompt 模板。
    # D19b: 把 usage_sink 透传进去，流结束时捕获末块用量。
    # D20-2: 把 history 透传进去，让模型看到多轮上下文。
    # D20-3: use_tools=True 时切换到两阶段工具调用链路，其余请求保持纯流式不变。
    chat_fn = stream_chat_with_tools if use_tools else stream_chat
    try:
        call_kwargs = dict(
            persona=persona, usage_sink=usage_sink, model=model, history=history
        )
        if rag_context:
            call_kwargs["context"] = rag_context  # 仅 RAG 命中时透传，保持旧调用方零影响
        async for token in chat_fn(message, temperature, **call_kwargs):
            reply_parts.append(token)
            yield f"data: {token}\n\n"
        succeeded = True
    except LLMError as exc:
        logger.error("流式生成失败：%s（retryable=%s）", exc.message, exc.retryable)
        # 错误事件仍在 data: 通道里，前端约定：以 [ERROR] 开头的是错误
        yield f"data: [ERROR] code=LLM_ERROR message={exc.message}\n\n"

    # D19b: 正文发完后，在 [DONE] 之前补发 [USAGE] 事件并记成本日志
    # 模拟流 / 出错时 usage_sink 为空，跳过；客户端读到 [DONE] 就关连接，顺序不能反
    if "usage" in usage_sink:
        event_text = build_usage_event(usage_sink["usage"])
        yield f"data: {event_text}\n\n"
        logger.info("用量记账 user=%s %s", username, event_text)

    # D20-2: 流正常结束才把本轮问答写进历史，失败时保持历史干净
    if succeeded and reply_parts:
        append_turn(sid, message, "".join(reply_parts))

    # 结束信号：无论成功还是错误，都以 [DONE] 收尾，保证客户端能正确关闭连接
    yield "data: [DONE]\n\n"


@app.post("/chat/stream", tags=["chat"])
async def chat_stream(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),  # D10: 必须登录才能调用
    _rate: None = Depends(rate_limit_dependency),    # D11: 每 IP 限流
):
    """SSE 流式聊天接口（D10 需要登录，D11 加限流）。

    注意和 /chat 的区别：
    - /chat 返回 ChatResponse（一次性 JSON），response_model=ChatResponse
    - /chat/stream 返回 StreamingResponse（逐块 SSE），没有 response_model
    - /chat/stream 多了 Depends(get_current_user)，未登录直接 401

    三个关键响应头（SSE 标准配置）：
    - Content-Type: text/event-stream  → 告诉客户端这是事件流
    - Cache-Control: no-cache          → 禁止缓存，保证实时
    - X-Accel-Buffering: no            → 告诉 Nginx 不要缓冲（生产环境必需，
                                          否则流式会被 Nginx 攒着一次性发出）
    """
    return StreamingResponse(
        event_stream(
            payload.message,
            payload.temperature,
            current_user.username,
            payload.persona,
            payload.model,
            payload.session_id,
            payload.use_tools,
            payload.use_rag,
            payload.top_k,
            payload.max_context_chars,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/items/{item_id}", tags=["demo"])
async def read_item(
    item_id: int,                                   # 路径参数
    q: str | None = Query(default=None, max_length=20),  # Query 参数 + 校验
) -> dict:
    """演示路径参数与 Query 参数（D8 教学用，非产品接口）。"""
    return {"item_id": item_id, "q": q}
