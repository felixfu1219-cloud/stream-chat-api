"""D17 真实效果对比：同一个问题，不同 persona 的输出差异（调真实 DeepSeek，花少量 token）。

运行（需已配置 DEEPSEEK_API_KEY）：
    .venv/Scripts/python.exe examples/d17_compare_live.py

对比三件事：
    1. default vs concise：同一个问题，字数差多少（约束要素的威力）
    2. teacher：输出是否按"结论→分点→代码"三段走（格式要素的威力）
    3. classifier：few-shot 能否让模型稳定输出 JSON（样例的威力）

用非流式调用（stream_chat 收集全文）方便一次性看完整对比。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.llm_client import has_api_key, stream_chat  # noqa: E402

QUESTION = "Python 里的装饰器是什么？"


async def collect(persona: str, message: str) -> str:
    """把流式 token 收集成完整字符串。"""
    parts = []
    async for token in stream_chat(message, temperature=0.3, persona=persona):
        parts.append(token)
    return "".join(parts)


async def main() -> None:
    if not has_api_key():
        print("未配置 DEEPSEEK_API_KEY，跳过真实对比。")
        print("设置环境变量后重跑即可看到 Prompt 效果差异。")
        return

    print(f"问题：{QUESTION}")
    print("temperature=0.3（降低随机性，让对比更公平）")
    print("=" * 64)

    # 对比 1 & 2：default / concise / teacher 回答同一个问题
    for persona in ("default", "concise", "teacher"):
        print(f"\n--- persona = {persona} ---")
        reply = await collect(persona, QUESTION)
        print(reply.strip())
        print(f"[字数: {len(reply)}]")

    # 对比 3：classifier 的 few-shot 效果
    print("\n" + "=" * 64)
    print("few-shot 分类测试（问的不是情感，但分类器模板要求只输出 JSON）")
    print("=" * 64)
    for msg in ("这bug气死我了", "刚升职加薪，太棒了"):
        reply = await collect("classifier", msg)
        print(f"  输入「{msg}」 → {reply.strip()}")


if __name__ == "__main__":
    asyncio.run(main())
