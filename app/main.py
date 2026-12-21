"""FastAPI 应用入口。

当前进度：阶段 0 · D7（项目骨架 + /health 接口）
后续会在此文件中逐步添加 /chat 流式接口、鉴权、限流等。
"""

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Stream Chat API",
    description="阶段 0 项目：从零搭建的流式聊天 API 服务",
    version="0.1.0",
)


class HealthResponse(BaseModel):
    """健康检查响应体。"""

    status: str
    version: str


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """健康检查接口：确认服务存活与当前版本。"""
    return HealthResponse(status="ok", version=app.version)
