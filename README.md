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
  test_d8.py ~ test_d12.py              # 各阶段测试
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

## 后续规划

阶段 0 打好了工程底座，接下来的路线：

- **阶段 1（第 3–5 周）**：接入真实 LLM API（OpenAI 兼容接口），保留现有 SSE 外壳不改动前端；Prompt 工程、Few-shot、JSON mode / Function Calling、Token 成本控制。项目升级为多模型客服问答机器人。
- **阶段 2**：RAG 检索增强（向量库、文档切分、召回重排）
- **阶段 3**：Agent 与工具调用、Evals 评估体系
- **阶段 4**：Docker / CI-CD 完整部署

> 当前流式回复为模拟生成（`fake_token_stream`），阶段 1 将替换为真实模型流式输出。
