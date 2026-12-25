"""D19b 参考答案：TODO A / TODO B 的具体代码（先自己填，卡住再看）。

这里不是可执行脚本，而是两处 TODO 的答案片段，方便对照。
"""

# ===========================================================================
# TODO A —— 填在 app/llm_client.py 的 _real_stream() 里，
#            位置：async for chunk in stream: 循环体内、if not chunk.choices 之前
# ===========================================================================
#
#                     if usage_sink is not None and chunk.usage is not None:
#                         usage_sink["usage"] = {
#                             "prompt_tokens": getattr(chunk.usage, "prompt_tokens", 0),
#                             "completion_tokens": getattr(chunk.usage, "completion_tokens", 0),
#                             "total_tokens": getattr(chunk.usage, "total_tokens", 0),
#                             "prompt_cache_hit_tokens": getattr(
#                                 chunk.usage, "prompt_cache_hit_tokens", 0
#                             ) or 0,
#                             "prompt_cache_miss_tokens": getattr(
#                                 chunk.usage, "prompt_cache_miss_tokens", 0
#                             ) or 0,
#                         }
#
# 要点：
#   - usage_sink 可能是 None（旧调用没传）→ 必须判空，否则 None["usage"] 报错
#   - chunk.usage 只在最后一块非 None → 用 getattr 取字段更稳
#   - 存纯 dict 而非 SDK 对象 → 上层 main/usage 不依赖 openai 类型，解耦

# ===========================================================================
# TODO B —— 填在 app/main.py 的 event_stream() 里，
#            位置：except LLMError 之后、yield "[DONE]" 之前
# ===========================================================================
#
#     if "usage" in usage_sink:
#         event_text = build_usage_event(usage_sink["usage"])
#         yield f"data: {event_text}\n\n"
#         logger.info("用量记账 user=%s %s", username, event_text)
#
# 要点：
#   - 模拟流 / 出错时 usage_sink 为空 → 用 "usage" in 判断，跳过
#   - 必须在 [DONE] 之前发，客户端读到 [DONE] 就关连接了
#   - 打日志用 logger.info，带上 username 便于按请求追踪成本
