"""D1 练习脚本：你的第一个异步程序。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe examples/hello_async.py

预期现象：三件事同时开始，总耗时约等于最慢的那件（2 秒），
而不是三件之和（3.5 秒）。
"""

import asyncio
import time


async def say_hello(name: str, delay: float) -> None:
    """模拟一个耗时任务，比如烧水、烤面包。"""
    print(f"[{name}] 开始，需要 {delay} 秒")
    # await 的意思：这里要等，但我不干等，把控制权交回事件循环，
    # 让它趁这段时间去干别的任务。
    await asyncio.sleep(delay)
    print(f"[{name}] 完成！")


async def main() -> None:
    """主协程：并发启动三个任务，并等待它们全部完成。"""
    start = time.perf_counter()

    # gather 把多个协程打包交给事件循环，让它们一起跑。
    await asyncio.gather(
        say_hello("烧水", 2),
        say_hello("烤面包", 1),
        say_hello("煎蛋", 0.5),
    )

    elapsed = time.perf_counter() - start
    print(f"\n全部完成，总耗时 {elapsed:.1f} 秒")
    print("如果是串行执行，需要 2 + 1 + 0.5 = 3.5 秒")


if __name__ == "__main__":
    # asyncio.run 负责启动事件循环、运行 main()、结束后关闭。
    asyncio.run(main())
