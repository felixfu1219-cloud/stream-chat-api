"""D19: 用量统计与成本计算模块（由 D19 练习成果正式化而来）。

把"统计每次调用花了多少 token / 多少钱"从练习脚本变成项目资产：
- is_peak_hour()      判断当前北京时间是否高峰时段
- estimate_cost()     按 token 明细和峰谷定价算人民币费用
- build_usage_event() 把用量格式化成 SSE 的 [USAGE] 事件文本

数据来源：DeepSeek 官方文档（2026-12 核对）
  https://api-docs.deepseek.com/zh-cn/quick_start/pricing
"""

from datetime import datetime, timedelta, timezone

BEIJING_TZ = timezone(timedelta(hours=8))

# deepseek-flash 价格（元 / 百万 token），峰谷定价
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


def is_peak_hour(now: datetime | None = None) -> bool:
    """是否高峰时段。now 可注入，方便测试不同时段。"""
    now = now or datetime.now(BEIJING_TZ)
    if now.weekday() >= 5:  # 周六周日全天空闲
        return False
    h, m = now.hour, now.minute
    return (9 <= h < 12) or (14 <= h < 18)


def estimate_cost(usage: dict, *, peak: bool | None = None) -> float:
    """按用量明细估算费用（元）。

    usage 是从末块 chunk.usage 提取的纯字典（不依赖 SDK 对象）：
        {"prompt_tokens", "completion_tokens", "total_tokens",
         "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"}
    """
    peak = is_peak_hour() if peak is None else peak
    table = PRICES["peak"] if peak else PRICES["offpeak"]
    hit = usage.get("prompt_cache_hit_tokens") or 0
    miss = usage.get("prompt_cache_miss_tokens") or 0
    out = usage.get("completion_tokens") or 0
    return (
        hit * table["input_cache_hit"]
        + miss * table["input_cache_miss"]
        + out * table["output"]
    ) / 1_000_000


def build_usage_event(usage: dict, *, peak: bool | None = None) -> str:
    """生成 SSE 的 [USAGE] 事件正文（不含 'data: ' 前缀和结尾换行）。

    格式扁平、和 [META] 风格一致，前端按空格分隔即可解析：
        [USAGE] prompt=9 completion=54 total=63 cache_hit=0 cost=0.000432 peak=1
    """
    peak = is_peak_hour() if peak is None else peak
    cost = estimate_cost(usage, peak=peak)
    return (
        f"[USAGE] prompt={usage.get('prompt_tokens', 0)} "
        f"completion={usage.get('completion_tokens', 0)} "
        f"total={usage.get('total_tokens', 0)} "
        f"cache_hit={usage.get('prompt_cache_hit_tokens', 0) or 0} "
        f"cost={cost:.6f} peak={int(peak)}"
    )
