# Stream Chat API 使用指南

## 鉴权与限流
- 调用 /login 传入用户名与密码，获取 JWT access_token，有效期 30 分钟。
- 调用 /chat/stream 时需在请求头携带 Authorization: Bearer <token>。
- 每个客户端 IP 每分钟最多 5 次请求，超限返回 429 与 Retry-After 头。

## SSE 事件协议
- 首条事件为 [META]，回显 user、temperature、persona、model、session_id、use_tools。
- 正文按 data: token 逐块推送，chunk 粒度由模型决定，客户端只需拼接。
- 若上游失败，流内发送 [ERROR] code=LLM_ERROR message=...，随后仍以 [DONE] 收尾。
- 真实模型调用结束时，在 [DONE] 前发送 [USAGE]，含 prompt、completion、total、cache_hit、cost、peak。

## 多轮与工具
- 带同一 session_id 请求可延续多轮记忆，服务端保留最近 6 轮，15 分钟不活跃自动过期。
- use_tools=true 时启用订单查询工具 get_order_status，可查询 A1001、A1002、A1003。
