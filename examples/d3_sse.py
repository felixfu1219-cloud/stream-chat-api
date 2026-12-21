"""D3 练习脚本：用原生 Python 手写一个 SSE 服务。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe examples/d3_sse.py

然后在另一个终端用 curl 验证流式效果：
    curl -N http://127.0.0.1:8001/stream

关键点：
    1. Content-Type 必须是 text/event-stream
    2. 每条消息格式是 "data: 内容\\n\\n"（两个换行结尾）
    3. wfile.flush() 强制立即发送，不缓冲 —— 这是"流式"的核心
    4. 用 "data: [DONE]\\n\\n" 作为结束信号（OpenAI 也用这个约定）
"""

import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class SSEHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # 只处理 /stream 路径
        if self.path != "/stream":
            self.send_error(404)
            return

        # 1. 设置 SSE 特有的响应头
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        # 模拟 AI 逐字生成的回答
        words = ["你", "好", "，", "我", "是", "一", "个", "流", "式", "回", "答", "。"]

        # 2. 逐块推送：每个字单独发一条 data 消息
        for word in words:
            message = f"data: {word}\n\n"
            self.wfile.write(message.encode("utf-8"))
            # 3. flush 强制把数据推出去，否则会攒在缓冲区里一次性发出
            #self.wfile.flush()
            time.sleep(0.5)  # 模拟模型生成一个字所需的时间

        # 4. 发送结束信号，客户端收到 [DONE] 就知道生成完了
        self.wfile.write(b"data: [DONE]\n\n")
        #self.wfile.flush()

    def log_message(self, fmt, *args):
        # 静默访问日志，让终端输出更干净（调试时可注释掉）
        pass


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8001), SSEHandler)
    print("SSE 服务已启动: http://127.0.0.1:8001/stream")
    print("另开一个终端运行: curl -N http://127.0.0.1:8001/stream")
    print("按 Ctrl+C 停止服务")
    server.serve_forever()
