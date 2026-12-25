"""D15 教学脚本：直连 LLM 客户端，看懂"非流式 vs 流式"。

运行：
    .venv/Scripts/python.exe examples/d15_llm_demo.py

无 key 时自动走模拟流，也能看到完整的逐 token 到达过程。
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.llm_client import has_api_key, stream_chat  # noqa: E402


async def main():
    print("=" * 60)
    print("D15 · LLM 客户端演示")
    print(f"模式：{'真实 DeepSeek API' if has_api_key() else '本地模拟流（无 key 降级）'}")
    print("=" * 60)

    message = "用一句话解释什么是流式输出"

    # --- 演示 1：模拟"非流式"——等全部生成完才一次性拿到 ---
    print("\n【1】非流式思维模型：等全部内容生成完，一次性返回")
    print("    （这里用收集所有 token 再打印来模拟，真实 API 是 stream=False）")
    t0 = time.monotonic()
    collected = []
    async for token in stream_chat(message, force_mock=not has_api_key()):
        collected.append(token)
    full = "".join(collected)
    elapsed = time.monotonic() - t0
    print(f"    等待 {elapsed:.2f}s 后拿到完整回复：{full}")

    # --- 演示 2：流式——每个 token 到达就立刻打印，带时间戳 ---
    print("\n【2】流式模型：每个 token 到达立刻显示（注意时间戳递增）")
    t0 = time.monotonic()
    count = 0
    async for token in stream_chat(message, force_mock=not has_api_key()):
        now = time.monotonic() - t0
        print(f"    [+{now:5.2f}s] {token!r}")
        count += 1
        if count >= 12:  # 只打印前 12 个，避免刷屏
            print("    ...（后续 token 省略）")
            break

    print("\n" + "=" * 60)
    print("关键观察：")
    print("  - 非流式：用户盯着空白等 N 秒，然后一次性蹦出全文")
    print("  - 流式  ：第一个字很快出现，之后逐字到达，用户感知更快")
    print("  - 两者内容完全一样，区别只在'到达时机'——这就是流式体验的价值")
    print("=" * 60)

    if not has_api_key():
        print("\n下一步：申请 DeepSeek API key 后，设环境变量即可切换真实模型：")
        print('  PowerShell: $env:DEEPSEEK_API_KEY="sk-你的key"')
        print('  Git Bash  : export DEEPSEEK_API_KEY="sk-你的key"')
        print("  设置后重跑本脚本，会自动走真实 DeepSeek API（无需改代码）")


if __name__ == "__main__":
    asyncio.run(main())
