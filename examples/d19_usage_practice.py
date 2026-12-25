"""D19 实践：统计每次 LLM 调用花了多少 token / 多少钱（填空版）

目标：
    给一次真实的 DeepSeek 流式调用"记账" —— 打印输入/输出/缓存 token 明细，
    并按官方峰谷价格算出这次调用的人民币费用。

运行（你自己终端，需先设好 DEEPSEEK_API_KEY）：
    .venv/Scripts/python.exe examples/d19_usage_practice.py

验收标准：
    能看到正文逐段输出，紧接着打印一份账单，形如：
        ------ 用量账单 ------
        输入 token : 42 (命中缓存 0 / 未命中 42)
        输出 token : 28
        总计 token : 70
        时段       : 高峰
        预估费用   : ¥0.000252
    （数字随问题变化，但字段齐全、费用数量级合理即通过）

提示：
    - 官方定价文档：https://api-docs.deepseek.com/zh-cn/quick_start/pricing
    - 流式 usage 说明：https://api-docs.deepseek.com/zh-cn/api/create-chat-completion
    - 参考答案在 examples/d19_solution.py，卡住再对照
"""

import asyncio
import os
from datetime import datetime, timedelta, timezone

from openai import AsyncOpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
THINKING_DISABLED = {"type": "disabled"}

# 官方文档核对的 deepseek-flash 价格（元 / 百万 token），峰谷定价
PRICES = {
    "peak": {  # 高峰：工作日 9:00-12:00、14:00-18:00（北京时间）
        "input_cache_hit": 0.04,
        "input_cache_miss": 2.0,
        "output": 8.0,
    },
    "offpeak": {  # 空闲：其余时段
        "input_cache_hit": 0.02,
        "input_cache_miss": 1.0,
        "output": 4.0,
    },
}

BEIJING_TZ = timezone(timedelta(hours=8))

# ---------------------------------------------------------------------------
# TODO 1：判断当前北京时间是否"高峰时段"
#   高峰 = 周一至周五（weekday() < 5）且时间在 9:00-12:00 或 14:00-18:00
#   提示：北京时间 = UTC+8，用 datetime.now(timezone(timedelta(hours=8)))
#   返回 True / False
# ---------------------------------------------------------------------------
def is_peak_hour() -> bool:
    now = datetime.now(BEIJING_TZ)
    if now.weekday() >= 5:  # 周六周日全天空闲
        return False
    h, m = now.hour, now.minute
    return (9 <= h < 12) or (14 <= h < 18)

# ---------------------------------------------------------------------------
# TODO 2：根据 usage 对象算费用（返回人民币 float，单位：元）
#   usage 是 SDK 返回的对象，有这些字段：
#     usage.prompt_cache_hit_tokens  命中缓存的输入 token
#     usage.prompt_cache_miss_tokens 未命中缓存的输入 token
#     usage.completion_tokens        输出 token
#     usage.prompt_tokens            输入 token 总数（= hit + miss）
#     usage.total_tokens             总 token
#   公式：每类 token 数 × 对应单价 ÷ 1_000_000，三档相加
#   先调用 is_peak_hour() 决定用 PRICES["peak"] 还是 PRICES["offpeak"]
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# TODO 3：流式调用 + 捕获 usage
#   要求：
#     1) create() 时除了 stream=True，还要传 stream_options={"include_usage": True}
#     2) 遍历 stream 时，边打印正文（delta.content）边记住最后一个带 usage 的 chunk
#     3) 返回 (完整正文字符串, usage 对象)
#   坑提醒（实测 DeepSeek 的实际返回）：
#      最后一个 chunk 的 choices 有 1 个元素，但 delta.content 是 None、
#      finish_reason="stop"，usage 挂在【chunk.usage】上（不在 choices[0] 里）。
#      所以别只在 `if delta.content:` 分支里干活，要在每次迭代都检查 chunk.usage，
#      否则最后一块没正文，容易被忽略。
#      补充：DeepSeek 即使不传 include_usage，最后一块也带 usage；传它是为了
#      兼容 OpenAI 标准（换别的模型行为一致），属于好习惯。
# ---------------------------------------------------------------------------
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
            stream_options={"include_usage": True},
            # TODO 3a: 在这里补上 stream_options 参数
            extra_body={"thinking": THINKING_DISABLED},
        )
        async for chunk in stream:
            # TODO 3b: 每次迭代都检查 chunk.usage（最后一块才有值，且没有正文）；
            #          然后再处理 delta.content 拼正文
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_text.append(delta.content)
                print(delta.content, end="", flush=True)
    return "".join(full_text), usage


# ---------------------------------------------------------------------------
# TODO 4：打印账单（调用上面三个函数，按验收标准格式输出）
# ---------------------------------------------------------------------------
async def main() -> None:
    question = "用一句话解释什么是 Token"
    print(f"用户：{question}\n模型：", end="", flush=True)
    text, usage = await stream_with_usage(question)
    print("\n")
    # TODO 4: 用 usage 打印账单（输入/输出/总计 token、时段、预估费用）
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
