"""D1 对照脚本：同步（串行）版本。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe examples/sync_demo.py

预期现象：三件事一件做完才做下一件，总耗时约 3.5 秒。
和 hello_async.py 对比着看，就能直观理解异步的价值。
"""

import time


def say_hello(name: str, delay: float) -> None:
    """普通的同步函数：time.sleep 会阻塞整个程序。"""
    print(f"[{name}] 开始，需要 {delay} 秒")
    time.sleep(delay)  # 阻塞：这段时间里程序原地空等，什么都做不了
    print(f"[{name}] 完成！")


def main() -> None:
    start = time.perf_counter()

    # 同步版本：必须等上一件做完，才能开始下一件。
    say_hello("烧水", 2)
    say_hello("烤面包", 1)
    say_hello("煎蛋", 0.5)

    elapsed = time.perf_counter() - start
    print(f"\n全部完成，总耗时 {elapsed:.1f} 秒")


if __name__ == "__main__":
    main()
