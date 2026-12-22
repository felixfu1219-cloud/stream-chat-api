"""D12: 请求日志中间件。

自动为每个 HTTP 请求记录：方法、路径、状态码、耗时、request_id。
用 contextvars 把 request_id 存进上下文，业务代码里随时能取到，
这样日志和错误响应可以共享同一个 ID。
"""

import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.logging_config import get_logger

logger = get_logger("app.access")


async def access_log_middleware(request: Request, call_next):
    """记录访问日志；没有 X-Request-Id 时自动生成一个。"""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())[:8]
    start = time.perf_counter()

    # 把 request_id 挂到 request.state，处理器里可以取用
    request.state.request_id = request_id

    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        # 异常交给全局处理器，这里记录后原样抛出
        duration = (time.perf_counter() - start) * 1000
        logger.error(
            "request_id=%s %s %s 500 %.1fms",
            request_id, request.method, request.url.path, duration,
        )
        raise

    duration = (time.perf_counter() - start) * 1000
    logger.info(
        "request_id=%s %s %s %s %.1fms",
        request_id, request.method, request.url.path, status_code, duration,
    )
    # 把 request_id 回传给客户端，前端报错时能报这个 ID
    response.headers["X-Request-Id"] = request_id
    return response
