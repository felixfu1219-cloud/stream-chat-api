"""D11: 限流与异常重试工具模块。

把这两个横切关注点从 main.py 拆出来，保持路由文件清爽。
- RateLimiter：滑动窗口日志限流器
- retry_with_backoff：带指数退避的异步重试装饰器

教学演示用，生产环境建议直接用成熟库：
- 限流：slowapi / fastapi-limiter（基于 Redis，支持多实例）
- 重试：tenacity（功能更全）
"""

import asyncio
import random
import time
from collections import defaultdict, deque

from fastapi import Request, status

from app.errors import AppError, CODE_RATE_LIMITED


class RateLimiter:
    """滑动窗口日志限流器。

    对每个 key（这里用客户端 IP）维护一个时间戳队列：
    - 每次请求：先删掉窗口之前的旧时间戳，再数剩余个数
    - 少于 max_requests：放行并记录本次时间戳
    - 达到上限：抛 429，并算出最早那个请求多久后滑出窗口

    为什么用 deque：双端队列，从左边弹过期时间戳是 O(1)，效率高。
    """

    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # key -> 时间戳队列；defaultdict 让新 key 自动建一个空 deque
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float:
        """检查是否允许请求。允许返回 0.0；超限返回需要等待的秒数。"""
        now = time.monotonic()  # 单调时钟，不受系统时间调整影响
        hits = self._hits[key]

        # 清掉窗口之外的旧时间戳（队首最旧）
        cutoff = now - self.window_seconds
        while hits and hits[0] <= cutoff:
            hits.popleft()

        if len(hits) < self.max_requests:
            hits.append(now)
            return 0.0  # 放行

        # 超限：最早那个请求滑出窗口后就能再请求
        retry_after = hits[0] - cutoff
        return max(retry_after, 0.0)

    def reset(self) -> None:
        """清空计数（测试用）。"""
        self._hits.clear()


# 全局限流器实例：每分钟每个 IP 最多 5 次
limiter = RateLimiter(max_requests=5, window_seconds=60)


def get_client_ip(request: Request) -> str:
    """取客户端真实 IP：优先 X-Forwarded-For 第一段。

    部署在 Nginx 后面时，request.client.host 是 Nginx 的 IP，
    所有用户会被当成同一个人限流。真实 IP 在 XFF 头里（第一段）。

    安全警告：XFF 是客户端可伪造的！生产环境必须配置可信代理，
    只信任来自已知代理的 XFF（uvicorn 的 --proxy-headers 机制），
    否则攻击者随便改头就能绕过限流。教学版简单读取，便于压测模拟多 IP。
    """
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def rate_limit_dependency(request: Request) -> None:
    """FastAPI 依赖：按客户端 IP 限流。

    加到任何接口参数上即可：dep: None = Depends(rate_limit_dependency)
    """
    client_ip = get_client_ip(request)
    wait = limiter.check(client_ip)
    if wait > 0:
        raise AppError(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code=CODE_RATE_LIMITED,
            message=f"请求过于频繁，请 {wait:.1f} 秒后重试",
            headers={"Retry-After": str(int(wait) + 1)},
        )


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    factor: float = 2.0,
    jitter: bool = True,
):
    """异步重试装饰器：失败后指数退避再试。

    - max_attempts：总共尝试几次（含第一次）
    - base_delay：第一次重试前等待的秒数
    - factor：等待时间的倍率（2 = 每次翻倍）
    - jitter：加随机抖动，避免多个客户端同时重试形成惊群

    用法：
        @retry_with_backoff(max_attempts=3, base_delay=0.1)
        async def call_external_api():
            ...

    注意：只对抛异常的情况重试。真实项目里还应区分异常类型——
    网络超时/5xx 值得重试，参数错误(4xx)重试也没用。
    """

    def decorator(func):
        async def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    last_error = exc
                    if attempt == max_attempts:
                        break  # 用尽力气，放弃
                    delay = base_delay * (factor ** (attempt - 1))
                    if jitter:
                        delay *= 0.5 + random.random() * 0.5  # 50%~100% 随机
                    await asyncio.sleep(delay)
            raise last_error  # 抛出最后一次异常

        return wrapper

    return decorator
