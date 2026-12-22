"""D12: 日志配置模块。

集中配置 logging，避免在 main.py 里散落 print。
- setup_logging()：配置格式、级别、输出目标
- get_logger()：各模块获取统一命名的 logger

教学版输出到控制台；生产环境应加 FileHandler 写文件 / 用 ELK 收集。
"""

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: int = logging.INFO) -> None:
    """配置根 logger。

    - level：默认 INFO，生产可调 WARNING 减少噪音
    - StreamHandler 输出到 stderr（uvicorn 也是，日志不会混进业务输出）
    """
    root = logging.getLogger()
    root.setLevel(level)

    # 避免重复添加 handler（多次调用 setup_logging 时）
    if root.handlers:
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """获取一个命名 logger，方便按模块过滤日志。"""
    return logging.getLogger(name)
