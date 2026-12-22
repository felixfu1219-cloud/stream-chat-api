"""D13: Locust 压测脚本。

运行（先启动服务，再开 locust）：
    终端1: .venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    终端2: .venv/Scripts/python.exe -m locust -f locustfile.py --headless \
               -u 20 -r 5 -t 30s --host http://127.0.0.1:8000

参数：-u 用户数, -r 每秒启动用户数, -t 运行时长, --headless 无界面模式

设计两类用户：
1. HealthUser：压 /health（无限流）→ 测服务纯吞吐基线
2. ChatUser：压 /chat/stream（有鉴权+限流）→ 看防护在并发下是否生效

关键技巧：用 X-Forwarded-For 给每个虚拟用户伪造不同 IP。
因为 D11 限流按 request.client.host，本机压测所有请求都来自 127.0.0.1，
不伪造 IP 的话所有用户共享一个限流桶，瞬间全 429，测不出真实分布。
真实部署在 Nginx 后，服务也会读 X-Forwarded-For 取真实 IP，所以这样模拟更贴近生产。
"""

import os

from locust import HttpUser, between, task

# 测试账号（与 app/main.py 的 FAKE_USERS_DB 一致）
TEST_USER = {"username": "alice", "password": "alice123"}


class HealthUser(HttpUser):
    """压健康检查接口：无限流，测纯吞吐。"""

    weight = 3          # 权重 3，比 ChatUser 多
    wait_time = between(0.5, 1.5)  # 每次请求后随机等 0.5~1.5 秒（模拟真人思考）

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 每个虚拟用户分配一个唯一 IP（基于 locust 分配的 user id）
        self.fake_ip = f"10.0.0.{self._user_number % 250 + 1}"

    @property
    def _user_number(self):
        # Locust HttpUser 没有公开 id，用环境/线程信息做个简单唯一值
        return id(self) % 100000

    @task
    def health(self):
        # 显式传 X-Forwarded-For；注意当前服务代码读的是 client.host，
        # 这个头用于演示"如果服务按 XFF 取 IP"的效果（生产版应启用）。
        self.client.get("/health", headers={"X-Forwarded-For": self.fake_ip})


class ChatUser(HttpUser):
    """压流式聊天接口：带鉴权 + 限流。"""

    weight = 1
    wait_time = between(1, 2)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fake_ip = f"10.1.0.{id(self) % 250 + 1}"

    def on_start(self):
        """每个用户启动时先登录，拿到 token。"""
        resp = self.client.post("/login", json=TEST_USER)
        if resp.status_code == 200:
            self.token = resp.json()["access_token"]
        else:
            self.token = None

    @task
    def chat_stream(self):
        if not self.token:
            return
        with self.client.post(
            "/chat/stream",
            json={"message": "hi"},
            headers={
                "Authorization": f"Bearer {self.token}",
                "X-Forwarded-For": self.fake_ip,  # 伪造不同 IP，独立限流桶
            },
            catch_response=True,
            stream=True,  # 流式响应：不一次性读完，更贴近真实 SSE 消费
        ) as resp:
            if resp.status_code == 429:
                # 429 是限流"预期行为"，不算失败——这正是我们要验证的防护
                resp.success()
            elif resp.status_code != 200:
                resp.failure(f"Unexpected status {resp.status_code}")
            else:
                # 消费完整流，确保连接正常关闭
                _ = list(resp.iter_content(chunk_size=1024))
