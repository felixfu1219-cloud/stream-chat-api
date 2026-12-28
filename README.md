# Stream Chat API

> 从零搭建的流式聊天 API 服务 —— AI 应用工程师学习计划「阶段 0：工程底座」作品集项目。

一个用 FastAPI 实现的流式聊天服务：**SSE 逐字输出、JWT 鉴权、滑动窗口限流、统一错误码、结构化日志、Locust 并发压测**。从 D1 的 `async/await` 基础一路搭到 D14 完整验收，每一步都配可运行脚本与测试。

**仓库地址**：<https://github.com/felixfu1219-cloud/stream-chat-api>

---

## 核心特性

| 能力 | 实现方式 | 位置 |
|------|----------|------|
| SSE 流式输出 | `StreamingResponse` + 异步生成器，逐字推送 `[META]` / 正文 / `[DONE]` | `app/main.py` |
| 参数校验 | Pydantic `Field` 约束，非法输入自动 422 | `app/main.py` |
| JWT 鉴权 | `OAuth2PasswordBearer` + 验签依赖，HS256 / 30 分钟过期 | `app/main.py` |
| 限流 | 滑动窗口日志（每 IP 5 次/分钟）+ `Retry-After` 头 | `app/ratelimit.py` |
| 异常重试 | 指数退避 + 随机抖动（装饰器） | `app/ratelimit.py` |
| 统一错误码 | 全局异常处理器，所有错误转成 `{code, message, request_id, details}` | `app/errors.py` |
| 结构化日志 | 分级日志 + 访问中间件，`request_id` 贯穿全链路 | `app/logging_config.py`、`app/middleware.py` |
| 并发压测 | Locust 两类用户模拟，验证限流在并发下按 IP 独立生效 | `locustfile.py` |

## 技术栈

- **语言**：Python 3.11
- **Web 框架**：FastAPI 0.115 + Uvicorn 0.34 + Pydantic 2.10
- **鉴权**：PyJWT 2.10（HS256）
- **数据**：Pandas 3.1 + NumPy 2.5（D4 数据清洗练习）
- **测试**：httpx 0.29（TestClient）
- **压测**：Locust 2.32
- **工具链**：Git / GitHub、Docker、Conventional Commits

## 架构

请求从进入服务到返回，依次经过：访问日志中间件（生成 `request_id`）→ 鉴权依赖（验 JWT）→ 限流依赖（查滑动窗口）→ 接口函数。任何环节出错都由全局异常处理器兜底，转成统一错误信封。

```mermaid
flowchart LR
    C[客户端] --> M[访问日志中间件<br/>生成 request_id]
    M --> A{鉴权依赖<br/>验 JWT}
    A -- 失败 --> E[统一错误处理器<br/>code + request_id]
    A -- 通过 --> R{限流依赖<br/>滑动窗口}
    R -- 超限 --> E
    R -- 放行 --> H[接口函数]
    H --> S[SSE 流式响应<br/>逐字推送]
    S --> C
    E --> C
    M -. 记录耗时/状态码 .-> L[(日志)]
```

## 快速开始

```bash
# 1. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
                                 # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动服务
uvicorn app.main:app --reload
```

打开 <http://127.0.0.1:8000/docs> 查看自动生成的交互式接口文档（Swagger UI）。

验证健康检查：

```bash
curl http://127.0.0.1:8000/health
# 期望返回: {"status":"ok","version":"0.1.0"}
```

## API 接口

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| `GET` | `/health` | 否 | 健康检查，返回服务状态与版本 |
| `POST` | `/login` | 否 | 登录，核对账号密码后签发 JWT（30 分钟有效） |
| `POST` | `/chat` | 否 | 非流式聊天骨架，校验参数后回显消息 |
| `POST` | `/chat/stream` | 是 | SSE 流式聊天，逐字返回，需 Bearer token + 受限流保护 |
| `GET` | `/items/{item_id}` | 否 | 路径参数与 Query 参数教学示例（非产品接口） |

测试账号：`alice / alice123`、`bob / bob123`（教学用明文，生产环境必须用数据库 + 密码哈希）。

### 鉴权用法（D10）

`/chat/stream` 需先登录拿 token，再带 `Authorization: Bearer` 头调用：

```bash
# 1. 登录拿 token
curl.exe -X POST http://127.0.0.1:8000/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"alice123"}'
# 返回 {"access_token":"eyJ...","token_type":"bearer"}

# 2. 带 token 调流式接口（-N 关闭缓冲，逐字显示）
curl.exe -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Authorization: Bearer <上一步的access_token>" \
  -H "Content-Type: application/json" \
  -d '{"message":"\u4f60\u597d"}'
# 预期输出：data: [META] user=alice ... → data: 逐字 → data: [DONE]
```

> 中文 body 用 `\u` 转义（`"你好"` → `"\u4f60\u597d"`）可避开 Windows 终端 GBK 编码导致的 JSON 解析失败。

流式响应带三个关键头：`Content-Type: text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`（防 Nginx 缓冲）。

### 统一错误格式（D12）

所有错误（含 401、422、404、429、500）都返回同一个信封：

```json
{
  "code": "AUTH_TOKEN_EXPIRED",
  "message": "登录已过期，请重新登录",
  "request_id": "a1b2c3d4",
  "details": null
}
```

| 业务码 | 含义 |
|--------|------|
| `AUTH_BAD_CREDENTIALS` | 用户名或密码错误 |
| `AUTH_TOKEN_EXPIRED` | token 过期 |
| `AUTH_TOKEN_INVALID` | token 伪造 / 签名无效 / 缺失 |
| `RATE_LIMITED` | 触发限流（附 `Retry-After` 头） |
| `VALIDATION_ERROR` | 参数校验失败（422） |
| `NOT_FOUND` | 资源不存在（404） |
| `INTERNAL_ERROR` | 未捕获异常（500） |

- `code`：机器可读的业务码，前端按它分支处理
- `request_id`：串联日志，排查时 `grep` 这个 ID 就能捞出完整请求链
- 每个响应（含成功）都带 `X-Request-Id` 响应头

## 测试

每个阶段都有独立的测试脚本，全部用 `TestClient` 编写，无需启动服务：

```bash
# 从项目根目录运行（脚本内已处理 sys.path）
for t in test_d8 test_d9 test_d10 test_d11 test_d12; do
  .venv/Scripts/python.exe examples/$t.py
done
```

| 脚本 | 覆盖内容 |
|------|----------|
| `test_d8.py` | 参数校验、路径参数、Query、依赖注入（10 用例） |
| `test_d9.py` | SSE 响应头、逐字格式、`[DONE]`、校验回归 |
| `test_d10.py` | 登录、带 token 访问、无 token / 伪造 / 过期 / 错密码各 401、公开接口回归（8 组） |
| `test_d11.py` | 限流 200×5 + 429×2、窗口恢复、指数退避重试（4 组） |
| `test_d12.py` | 统一错误信封、422 信封、request_id 透传与自动生成、404 信封（6 组） |

另有独立演示脚本：`examples/d10_jwt_demo.py`（JWT 签发/验签/篡改/过期）、`examples/d11_retry_demo.py`（重试时间戳）、`examples/regex_demo.py`（正则入门）。

## 压测（D13）

```bash
# 终端1：启动服务
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 终端2：无头模式压测（20 用户 / 每秒启动 5 个 / 持续 20 秒）
.venv/Scripts/python.exe -m locust -f locustfile.py --headless \
  -u 20 -r 5 -t 20s --host http://127.0.0.1:8000 --csv=reports/locust_report

# 交互式 Web UI（浏览器打开 http://localhost:8089 实时看曲线）
.venv/Scripts/python.exe -m locust -f locustfile.py --host http://127.0.0.1:8000
```

`locustfile.py` 含两类用户：`HealthUser`（压无限流的 `/health` 测吞吐基线）和 `ChatUser`（登录带 token 压 `/chat/stream`，用 `X-Forwarded-For` 模拟不同 IP 验证限流）。

实测结果（20 并发 / 20 秒）：

| 接口 | 请求数 | 平均响应 | 吞吐 |
|------|--------|----------|------|
| `GET /health` | 238 | 14.5ms | 13.9 req/s |
| `POST /chat/stream` | 33 | 18.6ms | 1.9 req/s |
| 聚合 | 276 | 15.9ms | 16.1 req/s |

同一伪造 IP 第 6 次请求被 429 拦截，换 IP 立即恢复 200 —— 限流按 IP 独立生效。

> 注意：Locust 在 `stream=True` 下记录的响应时间是「拿到响应头的时间」，不含读完整个 SSE 流的时间（D9 实测完整流约 4 秒）。

## Docker 运行

```bash
docker build -t stream-chat-api .
docker run -p 8000:8000 stream-chat-api
```

## 目录结构

```
app/
  __init__.py
  main.py            # 应用入口、模型定义、路由、JWT 鉴权依赖
  llm_client.py      # D15-D17: LLM 客户端（真实/模拟切换 + 错误处理 + Prompt 接入）
  prompts.py         # D17: Prompt 模板注册表 + messages 组装
  ratelimit.py       # D11: 滑动窗口限流 + 指数退避重试
  errors.py          # D12: 统一错误信封 + 全局异常处理器
  logging_config.py  # D12: 日志配置
  middleware.py      # D12: 访问日志中间件
examples/
  hello_async.py, sync_demo.py          # D1: 异步入门
  d2_tasks.py                           # D2: 并发工具
  d3_sse.py, d3_flush_demo.py           # D3: SSE 与 flush 对照
  d4_cleaning.py, data/                 # D4: Pandas 数据清洗
  d6_linux_practice.sh                  # D6: Linux 命令练习
  regex_demo.py                         # D8: 正则入门
  d10_jwt_demo.py                       # D10: JWT 原理演示
  d11_retry_demo.py                     # D11: 重试演示
  d15_llm_demo.py                       # D15: 非流式 vs 流式对比
  d17_prompt_demo.py                    # D17: Prompt 模板与 messages 组装
  d17_compare_live.py                   # D17: 真实 API 效果对比
  test_d8.py ~ test_d12.py, test_d16, test_d17  # 各阶段测试
  test_d19_integration.py, test_d20_stage1.py   # 阶段 1 集成与综合验收
  test_d28_stage2.py                            # 阶段 2 综合验收
  d20_*_practice.py, d21_*_practice.py ~ d27_*_practice.py  # D20-D27 练习与验收
  eval_questions.json                           # D26 评测题库（10 有依据 + 3 无依据）
app/rag/
  loader.py, chunker.py                         # D21: 文档加载与滑动窗口切分
  embedding.py                                  # D22: Embedding 抽象 + Hash/Local/Api 三档
  vectorstore.py, retriever.py                  # D23: 向量库、兼容校验与 Top-K 召回
  reranker.py, pipeline.py                      # D24/D25/D27: 重排、编排、持久化与字数预算
  eval.py                                       # D26: 检索层与生成层评估
data/
  docs/                                         # 知识库（api_guide.md / product_policy.md / faq.md）
  index/store.json                              # 运行产物：落盘索引（不进版本库）
notes/
  D6.md, D6_练习任务.md                  # D6 学习笔记
locustfile.py        # D13: 压测脚本
requirements.txt
Dockerfile
.gitattributes
.gitignore
```

## 阶段 0 验收清单

- [x] Python 异步编程：`async/await`、任务并发、超时控制、异步上下文
- [x] Web 基础：SSE 协议、flush 缓冲机制、HTTP 流式响应
- [x] 数据处理：Pandas 缺失值、去重键、混合格式日期
- [x] Git / GitHub：规范提交、分支、作品集仓库、代理配置
- [x] Linux / Git Bash：文件操作、进程管理、文本检索、后台部署
- [x] FastAPI：路由、Pydantic 校验、依赖注入、路径/Query 参数
- [x] SSE 流式接口：`/chat/stream` 逐字输出，真实 HTTP 验证时间戳
- [x] JWT 鉴权：登录签发、验签、过期、篡改防护，8 组测试全绿
- [x] 限流与重试：滑动窗口按 IP 限流、指数退避重试
- [x] 统一错误码与日志：错误信封、request_id 全链路串联
- [x] 并发压测：Locust 两类用户，限流防护在并发下验证通过
- [x] 全部测试脚本实跑通过，代码已提交并推送到 GitHub

## 版本控制

本项目使用 Git 管理，采用 [Conventional Commits](https://www.conventionalcommits.org/) 规范提交（`feat:` / `fix:` / `docs:` / `chore:` 等前缀）。远程仓库：<https://github.com/felixfu1219-cloud/stream-chat-api>

## 阶段 1 进展（LLM API 与 Prompt 工程）

- [x] D15：接入 DeepSeek（`app/llm_client.py` 统一客户端，有 key 走真实 API、无 key 降级模拟流）
- [x] D16：错误处理 + 端到端跑通（SDK 异常分类 / 建连阶段指数退避重试 / 流内 `[ERROR]` 事件；真实 DeepSeek 验证通过）
- [x] D17：Prompt 工程（`app/prompts.py` 模板注册表 + 四要素 System Prompt + Few-shot + 多轮历史；实测对比 529→28 字）
- [x] D18：Function Calling（两阶段工具调用 + JSON Schema 定义 + tool_calls 回填循环；用户亲手填空实跑通过）
- [x] D19：Token 成本控制与 usage 统计（流式 `stream_options.include_usage` 捕获末块 usage + 峰谷定价账单；用户亲手填空实跑通过）
- [x] D19b：usage 接入主服务（`_real_stream` 末块捕获写入 `usage_sink`，`event_stream` 在 `[DONE]` 前发 `[USAGE]` 并记日志；集成测试 + 真实 DeepSeek 端到端验证通过）
- [x] D20：多模型客服问答机器人 + 阶段 1 验收
  - D20-1：模型别名注册表（`app/models.py`：`fast→deepseek-flash`、`pro→deepseek-v4-pro`，未知回退）
  - D20-2：多轮会话记忆（`app/session.py`：内存 session、6 轮裁剪、15 分钟 TTL、失败不写回）
  - D20-3：客服人设 + 工具调用（`support` 模板 + `app/tools.py` 订单查询；两阶段 `tool_calls`，合并两轮 usage）
  - D20-4：综合验收（`examples/test_d20_stage1.py`；全仓 12 个测试脚本全绿）

### 阶段 1 验收结果

真实客服综合场景（同一 `session_id` 两轮：查订单 A1001 → 追问送达时间）全部通过：

| 能力 | 实现模块 | 验证要点 |
|------|---------|---------|
| SSE 流式 + 错误兜底 | `app/main.py` / `app/llm_client.py` | `[META] → 正文 → [USAGE] → [DONE]`；流内错误发 `[ERROR]` 且仍 `[DONE]` 收尾 |
| 鉴权 / 限流 / 日志链 | `app/main.py` / `app/ratelimit.py` | 无 token 401、每 IP 每分钟 5 次第 6 次 429、`request_id` 贯穿 |
| Prompt 工程 | `app/prompts.py` | 5 套模板（含 few-shot 分类与客服），未知 persona 回退不 500 |
| 模型路由 | `app/models.py` | 别名透传至 SDK，`model=pro` 实际调用 `deepseek-v4-pro` |
| 多轮记忆 | `app/session.py` | 第 2 轮 history 含上一轮问答；真实模型答出「你叫小明」 |
| 工具调用 | `app/tools.py` / `app/llm_client.py` | 探测轮非流式决策 → 执行工具 → 生成轮流式；两轮 `thinking=disabled` |
| 成本控制 | `app/usage.py` | 峰谷定价 + 缓存命中计费；末块 usage 与两轮 usage 合并记账 |

一键回归全部 12 个测试脚本（阶段 0 + 阶段 1）：

```bash
for f in examples/test_*.py examples/d20_*_practice.py; do .venv/Scripts/python.exe "$f" || break; done
```

> **成本观察**：客服链路的 tools schema + System Prompt + Few-shot 每轮都计入输入 token，
> 首次请求 `prompt=737 / cache_hit=0`（¥0.002114）；同一会话第 2 轮命中上下文缓存 `cache_hit=256`，
> 费用降到 ¥0.000828（综合验收中因前缀已缓存，第 1 轮 `cache_hit=384`、¥0.001377）。
> 缓存命中单价仅为未命中的 1/50，这是控制多轮 Agent 成本的关键杠杆。

### 配置 DeepSeek API key（可选）

`/chat/stream` 的数据源由 `app/llm_client.py` 统一封装：

- **已设 `DEEPSEEK_API_KEY`** → 调用真实 DeepSeek API（`deepseek-flash` 模型，关闭思考模式降低首字延迟）
- **未设 key** → 自动降级到本地模拟流，接口形态完全一致，方便无 key 时跑通全链路

设置方式（设置后无需改代码，重启服务即可切换）：

```bash
# Git Bash
export DEEPSEEK_API_KEY="sk-你的key"
# PowerShell
$env:DEEPSEEK_API_KEY="sk-你的key"
```

独立验证脚本：`examples/d15_llm_demo.py`（对比非流式与流式的 token 到达时机）、`examples/test_d16.py`（错误处理与流式协议测试）。

### Prompt 工程（D17）

Prompt 从写死的字符串升级为 `app/prompts.py` 里的模板注册表，改提示词不碰调用代码。每个模板按**角色 / 任务 / 约束 / 格式**四要素编写：

| persona | 说明 | 实测效果（同一问题，temperature=0.3） |
|---------|------|----------------------------------------|
| `default` | 友好中文助手（D15 原始行为） | 529 字，自由发挥 |
| `concise` | 一句话、30 字内、无客套话 | **28 字**，约束要素生效 |
| `teacher` | 先结论 → 分点 → 代码示例 | 928 字，严格三段结构 |
| `classifier` | Few-shot 情感分类，只输出 JSON | 稳定输出 `{"sentiment": "..."}` |

调用时通过 `persona` 字段选择模板，`[META]` 事件会回显当前 persona：

```bash
# 中文 body 用 \u 转义；Alpine 分类器用 few-shot 教模型输出格式
curl.exe -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Authorization: Bearer <TOKEN>" -H "Content-Type: application/json" \
  -d '{"message":"\u8fd9bug\u6c14\u6b7b\u6211\u4e86","persona":"classifier"}'
```

`build_messages()` 按固定顺序组装：`system → few-shot 样例对 → 多轮历史 → 本轮 user`（本轮输入永远最后，模型对它最敏感）。未知 persona 自动回退 `default`，不会 500。多轮历史为 D20 客服机器人打基础。

验证脚本：`examples/d17_prompt_demo.py`（本地看 messages 组装）、`examples/d17_compare_live.py`（真实 API 效果对比）、`examples/test_d17.py`（7 组结构测试）。

### Function Calling（D18）

模型本身不执行函数，只"提出请求"（`tool_calls`）——程序执行后把结果以 `role="tool"` 消息回填，模型再生成自然语言回答。这是所有 Agent 的底层机制。

完整实现见 `examples/d18_solution.py`，核心是两阶段调用：

```python
# 第 1 轮：带 tools 定义问模型
resp1 = await client.chat.completions.create(
    model="deepseek-flash", messages=messages, tools=TOOLS,
    extra_body={"thinking": {"type": "disabled"}},
)
message = resp1.choices[0].message
# 检查 message.tool_calls → 执行函数 → 构造 {"role":"tool","tool_call_id":id,"content":结果}

# 第 2 轮：把工具结果回填，让模型生成回答
resp2 = await client.chat.completions.create(
    model="deepseek-flash", messages=messages,  # 注意：也要传 thinking: disabled
)
```

> **踩坑记录**：两轮都传 `thinking: disabled` 保持模式一致，否则第 2 轮报 400 `reasoning_content must be passed back`。这是多轮工具调用最常见的坑。

练习方式：`examples/d18_practice.py` 是填空版（4 个 TODO），`examples/d18_solution.py` 是参考答案。先自己写，卡住再对照。

**流式错误处理（D16）**：SSE 流一旦开始，HTTP 200 已发出无法改状态码。因此 LLM 失败时，服务端在流内发一条 `data: [ERROR] code=LLM_ERROR message=...` 事件，前端读到 `[ERROR]` 前缀按错误处理，而不是当正文显示；随后仍以 `[DONE]` 收尾。重试只在**建连阶段**做（此时还没吐 token，重试安全），一旦开始生成就不再重试——避免用户看到重复内容。

> 真实模型的 chunk 是词/短语粒度（如"我是"、" your"），一个 token 可能 1~N 个字，不是严格一字一字。前端只管拼接 `data:` 内容即可，不要假设一个 chunk 一个字。

## 阶段 2 进展（RAG 检索增强）

从 D21 到 D28，把「用户问题」变成「带 `[1][2]` 引用的可追溯回答」，并建立了可复现的评估体系。

- [x] D21：文档加载与切分（`app/rag/loader.py`、`chunker.py`；3 篇知识库文档 → 14 个 chunk，滑动窗口 120 / overlap 30）
- [x] D22：Embedding 抽象（`app/rag/embedding.py`；128 维字符 n-gram 哈希向量 + L2 归一化，预留 local / api 档）
- [x] D23：向量库与召回（`app/rag/vectorstore.py`、`retriever.py`；`model_name`/`dim` 兼容校验，全库归一化矩阵点积 Top-K）
- [x] D24：启发式重排（`app/rag/reranker.py`；关键词 / 精确路径 / 标题同义别名 / 位置先验，量化重排收益）
- [x] D25：RAG 接入 `/chat/stream`（`app/prompts.py` 的 `rag` 模板 + `app/rag/pipeline.py` 编排；`[META]` 回显 `use_rag`/`rag_hits`，带引用回答、知识库外拒答）
- [x] D26：Evals 评估体系（`app/rag/eval.py` + `examples/eval_questions.json`；离线检索指标与真实生成层抽样评估）
- [x] D27：索引持久化与字数预算（`VectorStore.save/load` 原子落盘到 `data/index/store.json`；`budget_hits` 按整块裁剪并重编 `[1][2]`）
- [x] D28：阶段 2 综合验收（`examples/test_d28_stage2.py`；全仓 20 个脚本全绿）

### 阶段 2 验收结果

| 层次 | 指标 | 结果 |
|------|------|------|
| 检索层（离线、零 token） | `recall@3` / `hit@3` | `1.000` / `1.000`（10 道有依据题 + 3 道无依据题） |
| 纯向量召回 vs 启发式重排 | Top-1 / MRR | `0.700 → 0.900` / `0.817 → 0.950` |
| 生成层（真实 DeepSeek 抽样） | 引用率 / 无依据拒答率 | `100%` / `100%` |
| 成本与注入控制 | 字数预算 150 → 1200 | `prompt=183` → `prompt=353`（命中块数 1 → 3） |
| 工程化 | 索引重启复用 | 已有磁盘索引时 0 次重建，`rebuild_index()` 强制重建 |

开启 RAG 只需在 `/chat/stream` 请求体加 `"use_rag": true`（可选 `top_k` 1~10、`max_context_chars` 100~4000）；未开启时零检索开销，`persona` 保持原值、`rag_hits=0`，历史行为完全不变。

一键回归全部 20 个脚本（阶段 0 + 阶段 1 + 阶段 2）：

```bash
for f in examples/test_*.py examples/d20_*_practice.py \
         examples/d21_chunk_practice.py examples/d22_embedding_practice.py \
         examples/d23_retrieval_practice.py examples/d24_rerank_practice.py \
         examples/d25_rag_stream_practice.py examples/d26_eval_practice.py \
         examples/d27_persistence_budget_practice.py; do
  .venv/Scripts/python.exe "$f" || break
done
```

> 说明：`data/index/store.json` 是运行产物，已加入 `.gitignore`；首次请求或文档变更后自动构建/重建索引。

## 后续规划

- [x] **阶段 2**：RAG 检索增强（向量库、文档切分、召回重排、Evals 与持久化）
- **阶段 3**：Agent 与工具调用、Evals 评估体系深化
- **阶段 4**：Docker / CI-CD 完整部署
