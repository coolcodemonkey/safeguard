"""
SafeGuard Agent Service - 配置模块
从环境变量读取配置，兼容 Java 后端 application.yml 的变量名
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """全局配置，所有值从环境变量读取"""

    # ---- LLM 配置（兼容 SophNet / DeepSeek API） ----
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_API_URL: str = os.getenv("LLM_API_URL", "https://api.sophnet.com/v1/chat/completions")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "DeepSeek-V4-Flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # ---- Java 后端地址（RAG、记忆、检测服务均通过 Java 中转） ----
    JAVA_BACKEND_URL: str = os.getenv("JAVA_BACKEND_URL", "http://localhost:8080")

    # ---- Agent 服务自身端口 ----
    AGENT_SERVICE_PORT: int = int(os.getenv("AGENT_SERVICE_PORT", "8000"))

    # ---- ReAct 控制 ----
    MAX_REACT_STEPS: int = int(os.getenv("MAX_REACT_STEPS", "5"))


config = Config()
