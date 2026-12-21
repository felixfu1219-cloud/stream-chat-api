# Stream Chat API

阶段 0 项目：用 FastAPI 搭建的流式聊天 API 服务。

## 当前进度

### 基础部分（D1–D6，已完成）

- [x] D1：Python 异步 `async/await`（`examples/hello_async.py`）
- [x] D2：并发工具 `create_task` / `wait_for` / `async with`（`examples/d2_tasks.py`）
- [x] D3：SSE 流式协议 + flush 对照实验（`examples/d3_sse.py`、`d3_flush_demo.py`）
- [x] D4：Pandas 数据清洗（`examples/d4_cleaning.py`）
- [x] D5：Git 规范与 GitHub 作品集仓库
- [x] D6：Linux 基础命令与后台部署

### API 实现（D7–D14）

- [x] D7：项目骨架 + `/health` 健康检查接口
- [ ] D8：路由与 Pydantic 参数校验
- [ ] D9：`/chat` SSE 流式接口
- [ ] D10：JWT 鉴权
- [ ] D11：限流与异常重试
- [ ] D12：日志与统一错误码
- [ ] D13：并发压测
- [ ] D14：README 完善 + 阶段验收

## 本地运行

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

打开 http://127.0.0.1:8000/docs 查看接口文档。

验证健康检查：

```bash
curl http://127.0.0.1:8000/health
# 期望返回: {"status":"ok","version":"0.1.0"}
```

## Docker 运行

```bash
docker build -t stream-chat-api .
docker run -p 8000:8000 stream-chat-api
```

## 目录结构

```
app/
  __init__.py
  main.py          # 应用入口与路由
tests/             # 测试（后续阶段添加）
requirements.txt
Dockerfile
.gitignore
```

## 版本控制

本项目使用 Git 管理，采用 Conventional Commits 规范提交。
