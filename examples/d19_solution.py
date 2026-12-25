"""D19 参考答案：统计每次 LLM 调用的 token 与费用。

先自己填 examples/d19_usage_practice.py，卡住了再来看这份。
"""

import asyncio
import os
from datetime import datetime, timedelta, timezone

from openai import AsyncOpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
THINKING_DISABLED = {"type": "disabled"}

PRICES = {
    "peak": {
        "input_cache_hit": 0.04,
        "input_cache_miss": 2.0,
        "output": 8.0,
    },
    "offpeak": {
        "input_cache_hit": 0.02,
        "input_cache_miss": 1.0,
        "output": 4.0,
    },
}

BEIJING_TZ = timezone(timedelta(hours=8))


# TODO 1 答案
def is_peak_hour() -> bool:
    now = datetime.now(BEIJING_TZ)
    if now.weekday() >= 5:  # 周六周日全天空闲
        return False
    h, m = now.hour, now.minute
    return (9 <= h < 12) or (14 <= h < 18)


# TODO 2 答案
def estimate_cost(usage) -> float:
    table = PRICES["peak"] if is_peak_hour() else PRICES["offpeak"]
    hit = usage.prompt_cache_hit_tokens or 0
    miss = usage.prompt_cache_miss_tokens or 0
    out = usage.completion_tokens or 0
    cost = (
        hit * table["input_cache_hit"]
        + miss * table["input_cache_miss"]
        + out * table["output"]
    ) / 1_000_000
    return cost


# TODO 3 答案
async def stream_with_usage(question: str) -> tuple[str, object]:
    client = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=BASE_URL)
    full_text = []
    usage = None
    async with client:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": question}],
            temperature=0.3,
            stream=True,
            stream_options={"include_usage": True},  # 关键：让最后一块带 usage
            extra_body={"thinking": THINKING_DISABLED},
        )
        async for chunk in stream:
            # 关键顺序：先抓 usage！最后一块 choices 为空，若先 continue 会漏掉
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_text.append(delta.content)
                print(delta.content, end="", flush=True)
    return "".join(full_text), usage


# TODO 4 答案
async def main() -> None:
    question = "用一句话解释什么是 Token"
    print(f"用户：{question}\n模型：", end="", flush=True)
    text, usage = await stream_with_usage(question)
    print("\n")
    if usage is None:
        print("⚠️ 没有拿到 usage —— 检查是否传了 stream_options={'include_usage': True}")
        return
    peak = is_peak_hour()
    cost = estimate_cost(usage)
    print("------ 用量账单 ------")
    print(f"输入 token : {usage.prompt_tokens} "
          f"(命中缓存 {usage.prompt_cache_hit_tokens} / 未命中 {usage.prompt_cache_miss_tokens})")
    print(f"输出 token : {usage.completion_tokens}")
    print(f"总计 token : {usage.total_tokens}")
    print(f"时段       : {'高峰' if peak else '空闲'}")
    print(f"预估费用   : ¥{cost:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
