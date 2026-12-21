"""D3 补充实验：flush() 到底有没有用？（对照版）

为什么需要这个实验？
    原生 http.server 的 wbufsize 默认是 0（无缓冲），write 即发送，
    所以 flush() 在 d3_sse.py 里其实是多余的 —— 这正是你注释后没变化的原因。
    这里通过 wbufsize = 4096 打开写入缓冲，才能真正看到 flush 的作用。

运行方式：
    .venv/Scripts/python.exe examples/d3_flush_demo.py

然后分别在两个终端验证：
    curl.exe -N http://127.0.0.1:8002/flush      # 有 flush：逐字蹦出
    curl.exe -N http://127.0.0.1:8002/noflush    # 无 flush：攒到结束一次性涌出
"""

import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    # 关键：设置 4096 字节的写入缓冲区，制造"攒数据"的条件
    wbufsize = 4096

    def do_GET(self):
        use_flush = self.path == "/flush"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        print(f"[服务] 收到请求 {self.path}，flush={'开' if use_flush else '关'}")

        words = ["你", "好", "，", "我", "是", "一", "个", "流", "式", "回", "答", "。"]
        for word in words:
            self.wfile.write(f"data: {word}\n\n".encode("utf-8"))
            if use_flush:
                self.wfile.flush()          # 有 flush：每个字立刻推出
            time.sleep(0.2)                 # 让"逐字"效果肉眼可见

        self.wfile.write(b"data: [DONE]\n\n")
        if use_flush:
            self.wfile.flush()
        # 无 flush 时：所有数据攒在缓冲区，直到 handler 结束、连接关闭才一次性发出

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8002), Handler)
    print("对照实验服务已启动，端口 8002")
    print("终端A: curl.exe -N http://127.0.0.1:8002/flush")
    print("终端B: curl.exe -N http://127.0.0.1:8002/noflush")
    server.serve_forever()
