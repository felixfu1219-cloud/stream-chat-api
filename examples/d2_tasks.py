"""D2 练习脚本：gather 之外的三个并发工具。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe examples/d2_tasks.py

演示：
    1. create_task —— 把协程变成「后台任务」，可以先启动、稍后收结果
    2. wait_for    —— 给任务加超时，防止某个任务卡死拖垮全局
    3. async with  —— 异步上下文管理器（以自定义计时器为例）
"""

import asyncio
import time


async def fetch_user(user_id: int, delay: float) -> str:
    """模拟一个网络请求：等待 delay 秒后返回用户名。"""
    print(f"  [请求 {user_id}] 开始，网络耗时 {delay} 秒")
    await asyncio.sleep(delay)  # 模拟 I/O 等待，期间会让出控制权
    return f"user-{user_id}"


class Timer:
    """一个最小的异步上下文管理器，用来统计耗时。

    async with Timer() as t: 进入时调用 __aenter__，退出时调用 __aexit__。
    """

    async def __aenter__(self):
        self.start = time.perf_counter()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.perf_counter() - self.start
        print(f"  >> 本段耗时 {elapsed:.1f} 秒\n")


async def with_gather() -> None:
    """写法一：gather 一次性并发所有请求。"""
    print("【写法一】gather 并发 3 个请求")
    async with Timer():
        results = await asyncio.gather(
            fetch_user(1, 1.0),
            fetch_user(2, 1.0),
            fetch_user(3, 1.0),
        )
        print(f"  拿到结果: {results}")


async def with_create_task() -> None:
    """写法二：create_task 先启动任务，稍后再逐个 await 收结果。"""
    print("【写法二】create_task 先启动，再收结果")
    async with Timer():
        # create_task 把协程交给事件循环后立刻返回一个 Task 对象，
        # 此时任务已经在后台跑起来了，但我们还没等它。
        task1 = asyncio.create_task(fetch_user(1, 1.0))
        task2 = asyncio.create_task(fetch_user(2, 1.0))
        task3 = asyncio.create_task(fetch_user(3, 1.0))

        print("  三个任务已启动，现在可以做别的事...")
        await asyncio.sleep(2)  # 模拟「先忙点别的」
        print("  忙完了，开始收结果:")

        r1 = await task1
        r2 = await task2
        r3 = await task3
        print(f"  拿到结果: {[r1, r2, r3]}")


async def with_timeout() -> None:
    """写法三：wait_for 给任务设置超时。"""
    print("【写法三】wait_for 超时控制")
    async with Timer():
        try:
            # 这个请求要 3 秒，但我们只肯等 1 秒
            result = await asyncio.wait_for(fetch_user(99, 3.0), timeout=4.0)
            print(f"  拿到结果: {result}")
        except asyncio.TimeoutError:
            print("  !! 超时了：请求超过 1 秒未完成，被取消")


async def main() -> None:
    await with_gather()
    await with_create_task()
    await with_timeout()
    print("三种写法演示完毕。")


if __name__ == "__main__":
    asyncio.run(main())
