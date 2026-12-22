"""D10 教学脚本：抛开 FastAPI，纯玩 JWT 的签发与验证。

运行：
    .venv/Scripts/python.exe examples/d10_jwt_demo.py

这个脚本不启动服务器，只演示 PyJWT 的核心三个动作：
1. jwt.encode()  —— 用密钥把用户信息签成一个 token
2. jwt.decode()  —— 用密钥验证签名并还原用户信息
3. 篡改 / 过期 token 会被拒绝（验证防伪机制）

看懂这个脚本，再看 main.py 里的鉴权代码就毫无障碍。
"""

import time

import jwt  # PyJWT 库

# 密钥：签名的"印章"。真实项目必须从环境变量读，且足够长、足够随机。
# 这里写死只是为了教学演示。
SECRET_KEY = "d10-demo-secret-change-me-in-production"
ALGORITHM = "HS256"  # HMAC-SHA256，最常用的签名算法


def sign_token(username: str, expires_in: int = 60) -> str:
    """签发一个 JWT。

    payload 里放要传递的信息：
    - sub  (subject)：这个 token 代表谁 —— 用户名
    - exp  (expiration)：过期时间戳 —— PyJWT 会自动检查它
    - iat  (issued at)：签发时间
    """
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + expires_in,  # expires_in 秒后过期
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token


def verify_token(token: str) -> dict:
    """验证 token 并返回用户信息。

    jwt.decode 会做三件事：
    1. 检查签名是否用正确密钥签的（防篡改）
    2. 检查 exp 是否过期
    3. 校验算法是否匹配
    任何一项失败都会抛异常。
    """
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


def main() -> None:
    print("=" * 60)
    print("① 签发 token")
    print("=" * 60)
    token = sign_token("alice", expires_in=60)
    print(f"token = {token}")
    print(f"点数段数 = {len(token.split('.'))} 段（应为 3）")

    print()
    print("=" * 60)
    print("② 验证合法 token")
    print("=" * 60)
    payload = verify_token(token)
    print(f"验签通过，payload = {payload}")
    print(f"当前用户 = {payload['sub']}")

    print()
    print("=" * 60)
    print("③ 演示防篡改：改一个字符")
    print("=" * 60)
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    try:
        verify_token(tampered)
        print("!!! 竟然验证通过 —— 这不该发生")
    except jwt.InvalidTokenError as e:
        print(f"篡改被拒绝：{type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("④ 演示过期：签一个 1 秒就过期的 token")
    print("=" * 60)
    short = sign_token("bob", expires_in=1)
    print("等待 2 秒...")
    time.sleep(2)
    try:
        verify_token(short)
        print("!!! 过期token竟然通过 —— 这不该发生")
    except jwt.ExpiredSignatureError as e:
        print(f"过期被拒绝：{type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("⑤ 演示密钥错误：用别的密钥验证")
    print("=" * 60)
    try:
        jwt.decode(token, "WRONG-SECRET", algorithms=[ALGORITHM])
        print("!!! 错误密钥竟然通过 —— 这不该发生")
    except jwt.InvalidTokenError as e:
        print(f"密钥错误被拒绝：{type(e).__name__}: {e}")

    print()
    print("全部演示完成。记住三个动作：encode 签发 / decode 验证 / 异常即拒绝。")


if __name__ == "__main__":
    main()
