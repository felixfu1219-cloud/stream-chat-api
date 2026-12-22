"""D11 教学脚本：指数退避重试演示。

运行：
    .venv/Scripts/python.exe examples/d11_retry_demo.py

演示三种情况：
1. 前两次失败、第三次成功 → 重试后成功
2. 一直失败 → 达到最大次数后放弃
3. 对比"无重试"直接失败

用 base_delay=0.1 秒加快演示（真实项目通常用 1 秒起）。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ratelimit import retry_with_backoff  # noqa: E402

start = time.monotonic()


def elapsed() -> str:
    """返回从脚本开始到现在的时间，用于观察退避节奏。"""
    return f"+{time.monotonic() - start:.2f}s"


# ---------------------------------------------------------------------------
# 情况 1：模拟一个"前两次抽风、第三次恢复"的外部服务
# ---------------------------------------------------------------------------
call_count = 0


async def flaky_api() -> str:
    global call_count
    call_count += 1
    print(f"  [{elapsed()}] 第 {call_count} 次调用外部 API...")
    if call_count < 3:
        raise ConnectionError("503 Service Unavailable（模拟对方抽风）")
    return "调用成功，拿到数据"


@retry_with_backoff(max_attempts=4, base_delay=0.1, factor=2.0, jitter=False)
async def flaky_with_retry() -> str:
    # jitter=False 让等待时间固定为 0.1/0.2/0.4 秒，方便观察指数规律
    return await flaky_api()


# ---------------------------------------------------------------------------
# 情况 2：一个永远失败的服务
# ---------------------------------------------------------------------------
@retry_with_backoff(max_attempts=3, base_delay=0.1, factor=2.0, jitter=False)
async def always_fails() -> str:
    print(f"  [{elapsed()}] 尝试调用（注定失败）...")
    raise TimeoutError("连接超时（模拟对方彻底挂了）")


async def main() -> None:
    print("=" * 60)
    print("① 前两次失败、第三次成功 → 重试救回来了")
    print("=" * 60)
    result = await flaky_with_retry()
    print(f"结果: {result}")
    print(f"总共调用 {call_count} 次")

    print()
    print("=" * 60)
    print("② 一直失败 → 达到最大次数(3)后放弃")
    print("=" * 60)
    try:
        await always_fails()
        print("!!! 不该走到这里")
    except TimeoutError as e:
        print(f"最终放弃: {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("③ 对比：如果不重试，第一次失败就直接报错")
    print("=" * 60)
    try:
        await flaky_api()
    except ConnectionError as e:
        print(f"无重试 → 直接失败: {e}")

    print()
    print("演示完成。观察等待间隔 0.1 → 0.2 → 0.4 秒是指数翻倍。")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
