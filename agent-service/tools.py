"""
SafeGuard Agent Service - 工具定义

通过 @tool 装饰器定义 Agent 可调用的工具。
使用原生的 Function Calling（tool_choice="auto"），LLM 自主决定何时调用哪个工具。
底层通过 HTTP 调用 Java 后端已有的 RAG / 检测服务。

与旧版的关键改进：
  - 不再用正则解析 "Action: XXX"
  - LLM 返回结构化 tool_calls，100% 可解析
  - 工具描述自动注入 Prompt，LLM 知晓每个工具的能力
"""
import httpx
from typing import Optional
from langchain_core.tools import tool

from config import config


# ---- Java 后端 HTTP 客户端 ----

# Java 后端基础 URL，供工具调用已有的 RAG / 检测服务
JAVA_BASE = config.JAVA_BACKEND_URL


def _call_java_rag(query: str) -> list[dict]:
    """调用 Java 后端的 RAG 检索接口 GET /api/rag/query"""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{JAVA_BASE}/api/rag/query", params={"q": query})
            resp.raise_for_status()
            data = resp.json()
            # Java 返回格式: {"code": 200, "data": [...]}
            if data.get("code") == 200:
                return data.get("data", [])
            return []
    except Exception as e:
        return [{"content": f"RAG检索失败: {e}", "category": "error", "score": 0.0}]


def _call_java_memory(session_id: str, query: str) -> str:
    """调用 Java 后端的记忆检索接口 POST /api/memory/retrieve"""
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                f"{JAVA_BASE}/api/memory/retrieve",
                json={"sessionId": session_id, "query": query},
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") == 200:
                memories = data.get("data", [])
                if not memories:
                    return ""
                lines = ["【历史记忆】"]
                for m in memories:
                    prefix = "[长期]" if m.get("type") == "LONG_TERM" else "[短期]"
                    role = m.get("role", "unknown")
                    content = m.get("summary") or m.get("content", "")
                    lines.append(f"{prefix} [{role}] {content}")
                return "\n".join(lines)
            return ""
    except Exception:
        return ""


# ---- LangChain Tool 定义 ----

@tool
def search_knowledge(query: str) -> str:
    """
    搜索反诈知识库，获取与查询相关的诈骗类型、防范建议等参考信息。
    当需要查询具体诈骗知识、法律法规、防范技巧时使用此工具。
    调用时机：用户问题涉及具体诈骗类型的识别、风险判断、防范措施时。
    """
    results = _call_java_rag(query)
    if not results:
        return "未在反诈知识库中找到相关内容。"

    lines = ["【反诈知识库检索结果】"]
    for i, r in enumerate(results[:5], 1):
        category = r.get("category", "综合知识")
        content = r.get("content", "")
        score = r.get("score", 0)
        lines.append(f"\n--- 结果{i}（相关度: {score:.2f}）---")
        lines.append(f"分类: {category}")
        lines.append(f"内容: {content[:300]}")
    return "\n".join(lines)


@tool
def analyze_text(text: str) -> str:
    """
    分析文本内容，识别其中的诈骗特征、风险等级和防范建议。
    用于对用户提供的聊天记录、短信、消息进行诈骗风险评估。
    调用时机：需要判断一段文本是否涉及诈骗、识别诈骗类型时。
    输入：需要分析的文本内容。
    """
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        base_url=config.LLM_API_URL,
        api_key=config.LLM_API_KEY,
        model=config.LLM_MODEL,
        temperature=0.3,
    )

    from prompts import REACT_SYSTEM_PROMPT

    # 先检索相关知识作为上下文
    rag_context = _call_java_rag(text)
    rag_text = ""
    if rag_context:
        rag_text = "\n".join([
            f"- {r.get('category', '')}: {r.get('content', '')[:200]}"
            for r in rag_context[:3]
        ])

    prompt = f"""{REACT_SYSTEM_PROMPT}

## 参考知识
{rag_text}

## 待分析文本
{text}

请分析并输出 JSON。"""

    response = llm.invoke(prompt)
    return response.content


@tool
def detect_audio_file(file_path: str) -> str:
    """
    检测音频文件是否存在AI语音克隆/伪造。
    调用时机：用户提供音频文件并询问是否涉及AI换声或声音伪造时。
    输入：音频文件的本地路径。
    """
    try:
        # 音频检测直接调 Python Flask 服务（端口5000），不走 Java 中转
        import httpx
        with httpx.Client(timeout=30.0) as client:
            with open(file_path, "rb") as f:
                resp = client.post(
                    "http://localhost:5000/audio/detect",
                    files={"file": f},
                )
            resp.raise_for_status()
            data = resp.json()
            label = data.get("label", "未知")
            spoof = data.get("spoofProb", 0)
            bonafide = data.get("bonafideProb", 0)
            conf = data.get("confidence", 0)
            risk = data.get("riskLevel", "未知")
            return (
                f"音频检测完成:\n"
                f"- 标签: {label}\n"
                f"- 伪造概率: {spoof * 100:.2f}%\n"
                f"- 真实概率: {bonafide * 100:.2f}%\n"
                f"- 置信度: {conf * 100:.2f}%\n"
                f"- 风险等级: {risk}"
            )
    except Exception as e:
        return f"音频检测失败: {e}"


@tool
def detect_video_file(file_path: str) -> str:
    """
    检测视频文件是否存在AI换脸/深度伪造。
    调用时机：用户提供视频文件并询问是否涉及AI换脸时。
    输入：视频文件的本地路径。
    """
    try:
        import httpx
        with httpx.Client(timeout=60.0) as client:
            with open(file_path, "rb") as f:
                resp = client.post(
                    "http://localhost:5002/api/detect/video",
                    files={"file": f},
                )
            resp.raise_for_status()
            data = resp.json()
            label = data.get("label", "未知")
            fake_prob = data.get("fakeProb", data.get("fake_prob", 0))
            real_prob = data.get("realProb", data.get("real_prob", 0))
            conf = data.get("confidence", 0)
            risk = data.get("riskLevel", data.get("risk_level", "未知"))
            return (
                f"视频检测完成:\n"
                f"- 标签: {label}\n"
                f"- 伪造概率: {fake_prob * 100:.2f}%\n"
                f"- 真实概率: {real_prob * 100:.2f}%\n"
                f"- 置信度: {conf * 100:.2f}%\n"
                f"- 风险等级: {risk}"
            )
    except Exception as e:
        return f"视频检测失败: {e}"


# 所有可用工具的列表，供 graph.py 注册
ALL_TOOLS = [search_knowledge, analyze_text, detect_audio_file, detect_video_file]


def get_tool_descriptions(context_type: Optional[str] = None) -> str:
    """
    根据上下文类型构建工具描述文本，注入 Planning Prompt。
    与旧版 ToolRegistry.buildToolDescriptions() 功能一致。

    context_type 可选值：text, audio, video, None（全部）
    """
    # 上下文感知过滤
    if context_type == "text":
        tools = [t for t in ALL_TOOLS if t.name in ("search_knowledge", "analyze_text")]
    elif context_type == "audio":
        tools = [t for t in ALL_TOOLS if t.name != "detect_video_file"]
    elif context_type == "video":
        tools = [t for t in ALL_TOOLS if t.name != "detect_audio_file"]
    else:
        tools = ALL_TOOLS

    lines = []
    for t in tools:
        # LangChain tool 的 description 属性即 @tool 装饰器下的 docstring
        desc = t.description or ""
        lines.append(f"- **{t.name}**: {desc}")
    return "\n".join(lines)
