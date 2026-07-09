"""
SafeGuard Agent Service - FastAPI 入口

启动命令:
  cd agent-service
  pip install -r requirements.txt
  python main.py

服务端口默认 8000，可通过 AGENT_SERVICE_PORT 环境变量覆盖。

提供三个核心端点：
  POST /api/agent/analyze       - 通用多模态分析
  POST /api/agent/analyze/text  - 纯文本分析
  POST /api/agent/detect        - 音视频文件检测

所有端点返回流式 SSE（Server-Sent Events），前端可实时看到 Agent 推理过程。
"""
import json
import uuid
import time
import asyncio
from typing import Optional

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config import config
from graph import agent_graph


# ---- FastAPI 应用 ----

app = FastAPI(
    title="SafeGuard Agent Service",
    description="基于 LangGraph 的多 Agent 反诈骗检测编排引擎",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- 请求模型 ----

class AnalyzeRequest(BaseModel):
    """通用分析请求，与 Java OrchestratorRequest 对齐"""
    query: str
    session_id: Optional[str] = None
    mode: Optional[str] = "ANALYSIS"  # ANALYSIS / SIMULATION / MULTI_MODAL
    file_path: Optional[str] = None
    file_type: Optional[str] = None   # audio / video


class TextAnalysisRequest(BaseModel):
    """纯文本分析请求"""
    text: str
    session_id: Optional[str] = None


# ---- SSE 事件流辅助函数 ----

async def sse_event(event_type: str, data: dict | str) -> str:
    """构造一条 SSE 事件"""
    if isinstance(data, dict):
        data = json.dumps(data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n"


# ---- 核心分析逻辑 ----

async def run_agent_stream(query: str, session_id: str, mode: str,
                           file_path: Optional[str] = None,
                           file_type: Optional[str] = None):
    """
    运行 LangGraph Agent 并以 SSE 流式返回每步状态。

    LangGraph 的 astream_events 可以捕获每个节点的执行事件，
    我们将这些事件转为 SSE 推送给前端，实现推理过程可视化。
    """
    start_time = time.time()

    # 初始状态
    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "plan": [],
        "step_idx": -1,
        "tool_results": [],
        "reflection_notes": "",
        "retry_count": 0,
        "final_report": "",
        "session_id": session_id,
        "mode": mode,
        "file_path": file_path,
        "file_type": file_type,
    }

    # 用于 LangGraph checkpoint 的 thread_id
    config = {"configurable": {"thread_id": session_id}}

    try:
        # 使用 astream_events 获取每一步的执行事件
        async for event in agent_graph.astream_events(initial_state, config, version="v2"):
            kind = event.get("event")

            if kind == "on_chain_start":
                # 节点开始执行
                node_name = event.get("name", "unknown")
                if node_name in ("planning", "executor", "tools", "reflection", "finalize"):
                    yield await sse_event("node_start", {
                        "node": node_name,
                        "timestamp": int(time.time() * 1000),
                    })

            elif kind == "on_chat_model_stream":
                # LLM 流式输出 token（仅在 executor 节点可以获取）
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield await sse_event("token", {"content": chunk.content})

            elif kind == "on_tool_start":
                # 工具开始执行
                tool_name = event.get("name", "unknown")
                yield await sse_event("tool_start", {
                    "tool": tool_name,
                    "timestamp": int(time.time() * 1000),
                })

            elif kind == "on_tool_end":
                # 工具执行完成
                tool_name = event.get("name", "unknown")
                output = event.get("data", {}).get("output", "")
                if hasattr(output, "content"):
                    output = output.content
                yield await sse_event("tool_end", {
                    "tool": tool_name,
                    "output": str(output)[:500],
                    "timestamp": int(time.time() * 1000),
                })

            elif kind == "on_chain_end":
                # 节点执行完成
                node_name = event.get("name", "unknown")
                if node_name in ("planning", "executor", "tools", "reflection", "finalize"):
                    output = event.get("data", {}).get("output", {})
                    yield await sse_event("node_end", {
                        "node": node_name,
                        "timestamp": int(time.time() * 1000),
                    })

        # 最终结果
        final_state = agent_graph.get_state(config)
        if final_state and final_state.values:
            final_report = final_state.values.get("final_report", "")
            elapsed_ms = int((time.time() - start_time) * 1000)
            yield await sse_event("done", {
                "final_report": final_report,
                "processing_time_ms": elapsed_ms,
            })

    except Exception as e:
        yield await sse_event("error", {"message": str(e)})


# ---- HTTP 端点 ----

@app.post("/api/agent/analyze")
async def analyze(request: AnalyzeRequest):
    """
    通用多模态分析端点。

    支持三种模式：
      - ANALYSIS: 纯文本分析
      - SIMULATION: 诈骗场景模拟
      - MULTI_MODAL: 音视频文件检测
    """
    session_id = request.session_id or str(uuid.uuid4())

    return StreamingResponse(
        run_agent_stream(
            query=request.query,
            session_id=session_id,
            mode=request.mode or "ANALYSIS",
            file_path=request.file_path,
            file_type=request.file_type,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Session-Id": session_id,
        },
    )


@app.post("/api/agent/analyze/text")
async def analyze_text(request: TextAnalysisRequest):
    """纯文本分析端点（兼容旧版 Java AgentController）"""
    session_id = request.session_id or str(uuid.uuid4())

    return StreamingResponse(
        run_agent_stream(
            query=request.text,
            session_id=session_id,
            mode="ANALYSIS",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Session-Id": session_id,
        },
    )


@app.post("/api/agent/detect")
async def detect_multimodal(
    file: UploadFile = File(...),
    type: str = Form(...),
    text: Optional[str] = Form(None),
):
    """
    多模态检测端点（兼容旧版 Java AgentController）。

    接收音频/视频文件上传，保存到临时目录后交给 LangGraph Agent 处理。
    """
    import tempfile
    import os

    # 保存上传文件到临时目录
    suffix = os.path.splitext(file.filename or "")[1] or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        file_path = tmp.name

    session_id = str(uuid.uuid4())
    effective_text = text or f"请检测此{'音频' if type == 'audio' else '视频'}文件"

    return StreamingResponse(
        run_agent_stream(
            query=effective_text,
            session_id=session_id,
            mode="MULTI_MODAL",
            file_path=file_path,
            file_type=type,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Session-Id": session_id,
        },
    )


@app.get("/health")
async def health():
    """健康检查端点"""
    return {
        "status": "ok",
        "service": "SafeGuard Agent Service",
        "version": "2.0.0",
        "llm_model": config.LLM_MODEL,
    }


# ---- 启动入口 ----

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=config.AGENT_SERVICE_PORT,
        reload=False,
    )
