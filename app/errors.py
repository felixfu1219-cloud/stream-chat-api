"""D12: 统一错误码模块。

所有错误都返回同一个信封结构：
    {
      "code": "AUTH_TOKEN_EXPIRED",     # 机器可读的业务码
      "message": "登录已过期，请重新登录",  # 人可读的提示
      "request_id": "req-a1b2c3",       # 串联日志
      "details": null                    # 可选的额外信息
    }

做法：
1. 定义业务码常量（集中管理，前端可对照）
2. AppError 自定义异常，业务代码 raise 它
3. 注册全局异常处理器：AppError / 请求校验错误 / 未捕获异常 都转成信封
"""

from typing import Any

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.logging_config import get_logger

logger = get_logger("app.errors")

# ---------------------------------------------------------------------------
# 业务错误码：集中定义，前端按 code 判断逻辑
# 命名规范：模块_具体错误，全大写下划线
# ---------------------------------------------------------------------------
CODE_BAD_CREDENTIALS = "AUTH_BAD_CREDENTIALS"
CODE_TOKEN_EXPIRED = "AUTH_TOKEN_EXPIRED"
CODE_TOKEN_INVALID = "AUTH_TOKEN_INVALID"
CODE_RATE_LIMITED = "RATE_LIMITED"
CODE_VALIDATION_ERROR = "VALIDATION_ERROR"
CODE_NOT_FOUND = "NOT_FOUND"
CODE_INTERNAL_ERROR = "INTERNAL_ERROR"


class AppError(Exception):
    """业务异常：带 HTTP 状态码 + 业务码 + 提示信息。

    业务代码里直接 raise AppError(...)，全局处理器会转成统一信封。
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers
        super().__init__(message)


def error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str = "no-request-id",
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """构造统一的错误响应体。"""
    return JSONResponse(
        status_code=status_code,
        content={
            "code": code,
            "message": message,
            "request_id": request_id,
            "details": details,
        },
        headers=headers,
    )


def _request_id(request: Request) -> str:
    """取 request_id：优先用中间件生成/透传的，其次请求头，最后兜底。

    中间件会把 ID 挂到 request.state.request_id（没带则自动生成），
    异常处理器从这里取，就能和响应头 X-Request-Id 保持一致。
    """
    return (
        getattr(request.state, "request_id", None)
        or request.headers.get("x-request-id")
        or "no-request-id"
    )


# ---------------------------------------------------------------------------
# 全局异常处理器：注册到 FastAPI app 上
# ---------------------------------------------------------------------------
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """处理我们主动抛的业务异常。"""
    rid = _request_id(request)
    logger.warning(
        "业务异常 request_id=%s path=%s code=%s message=%s",
        rid, request.url.path, exc.code, exc.message,
    )
    return error_response(
        exc.status_code, exc.code, exc.message, rid, exc.details, exc.headers
    )


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """把 Pydantic 422 校验错误统一成信封。"""
    rid = _request_id(request)
    # 把嵌套的 errors 列表简化成 {字段: 提示} 的字典，前端更好用
    details = {}
    for err in exc.errors():
        loc = err.get("loc", [])
        field = str(loc[-1]) if loc else "body"
        details[field] = err.get("msg", "校验失败")
    logger.warning("参数校验失败 request_id=%s path=%s", rid, request.url.path)
    return error_response(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        CODE_VALIDATION_ERROR,
        "请求参数校验失败",
        rid,
        details,
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """把 FastAPI/Starlette 自带的 HTTPException（如 401/404）统一成信封。

    D10 的鉴权依赖抛的就是它——这样"没带 token"也能走统一格式了。
    """
    rid = _request_id(request)
    code = CODE_NOT_FOUND if exc.status_code == 404 else CODE_TOKEN_INVALID
    logger.warning(
        "HTTP异常 request_id=%s path=%s status=%s",
        rid, request.url.path, exc.status_code,
    )
    # 保留原异常的响应头（如 OAuth2 的 WWW-Authenticate: Bearer），
    # 否则 401 会丢失规范要求的头 —— 这是测试抓到的真实 bug
    return error_response(
        exc.status_code,
        code,
        str(exc.detail),
        rid,
        headers=dict(exc.headers) if exc.headers else None,
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """兜底：未捕获异常统一返回 500，避免把堆栈细节泄露给客户端。"""
    rid = _request_id(request)
    logger.exception(
        "未处理异常 request_id=%s path=%s", rid, request.url.path
    )
    return error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        CODE_INTERNAL_ERROR,
        "服务器内部错误，请稍后重试",
        rid,
    )
