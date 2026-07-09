"""
SafeGuard Agent Service - LangGraph 编排引擎

基于 LangGraph StateGraph 实现 Plan-Execute-Reflect 三阶段多 Agent 编排。
图结构：

  START
    │
    ▼
  [planning] ──► LLM 制定执行计划
    │
    ▼
  [executor] ──► 按计划逐步调用工具（Function Calling）
    │  ▲
    │  └── tool 执行完返回 executor
    │
    ▼
  [reflection] ──► LLM 反思执行结果
    │
    ├── verdict=PASS ──► [finalize] ──► 生成综合报告
    │
    └── verdict=RETRY ──► 回到 [executor]（最多2次重试）

与旧版 AgentOrchestrator 的关键差异：
  1. 图式编排替代固定三阶段流水线 - 条件路由、循环重试
  2. 原生 Function Calling 替代文本解析 - LLM 自动选择工具
  3. Planning + Reflection 闭环 - 自主纠错
  4. 断点续传就绪 - LangGraph checkpoint 支持
"""
import json
import time
from typing import Literal

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

from config import config
from state import AgentState
from tools import ALL_TOOLS, get_tool_descriptions
from prompts import PLANNING_PROMPT, REFLECTION_PROMPT, FINAL_REPORT_PROMPT


# ---- LLM 实例 ----
# bind_tools 是关键：告诉 LLM 有哪些工具可用，LLM 自主决定调用哪个
# 这替代了旧版 ReActService 中用正则解析 "Action: XXX" 的方式
llm = ChatOpenAI(
    base_url=config.LLM_API_URL,
    api_key=config.LLM_API_KEY,
    model=config.LLM_MODEL,
    temperature=config.LLM_TEMPERATURE,
    max_tokens=config.LLM_MAX_TOKENS,
).bind_tools(ALL_TOOLS)

# 不带 tool binding 的 LLM，用于不需要调工具的节点（planning / reflection / finalize）
llm_no_tools = ChatOpenAI(
    base_url=config.LLM_API_URL,
    api_key=config.LLM_API_KEY,
    model=config.LLM_MODEL,
    temperature=0.3,
    max_tokens=config.LLM_MAX_TOKENS,
)


# ---- 图节点 ----

def planning_node(state: AgentState) -> dict:
    """
    Planning 节点：LLM 制定执行计划。

    根据用户请求和可用工具列表，LLM 输出一个结构化的执行计划。
    计划包含多个步骤，每步指定任务描述和对应工具。
    """
    query = state["messages"][0]["content"] if state["messages"] else ""
    mode = state.get("mode", "ANALYSIS")
    context_type = state.get("file_type", "text")

    tool_desc = get_tool_descriptions(context_type)
    prompt = PLANNING_PROMPT.format(query=query, tool_descriptions=tool_desc, context_type=mode)

    response = llm_no_tools.invoke(prompt)
    content = response.content.strip()

    # 解析 LLM 返回的 JSON 计划
    plan = []
    try:
        # 处理可能的 markdown 代码块包裹
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        parsed = json.loads(content)
        plan = parsed.get("plan", [])
    except (json.JSONDecodeError, IndexError):
        # JSON 解析失败时使用默认计划
        plan = [
            {"step": 1, "task": "检索反诈知识库相关信息", "tool": "search_knowledge"},
            {"step": 2, "task": "分析用户文本的诈骗特征", "tool": "analyze_text"},
            {"step": 3, "task": "生成最终风险评估报告", "tool": "finalize"},
        ]

    return {
        "plan": plan,
        "step_idx": 0,
        "retry_count": 0,
        "reflection_notes": "",
    }


def executor_node(state: AgentState) -> dict:
    """
    Executor 节点：LLM 根据当前步骤选择工具并执行。

    利用 LangGraph 的 ToolNode + LLM bind_tools，
    LLM 自主判断是调用工具还是给出文本回复。
    如果 LLM 返回 tool_calls，图会自动路由到 tools 节点执行。
    如果 LLM 返回普通文本，说明当前步骤完成，进入下一步。
    """
    plan = state.get("plan", [])
    step_idx = state.get("step_idx", 0)
    query = state["messages"][0]["content"] if state["messages"] else ""

    # 所有计划步骤已完成
    if step_idx >= len(plan):
        return {"step_idx": step_idx}

    current_step = plan[step_idx]

    # 如果计划最后一步是 finalize，直接跳过 executor
    if current_step.get("tool") == "finalize":
        return {"step_idx": len(plan)}

    # 构建提示：告诉 LLM 当前该做什么
    step_prompt = (
        f"## 用户请求\n{query}\n\n"
        f"## 当前任务\n步骤 {current_step['step']}: {current_step['task']}\n"
        f"推荐工具: {current_step['tool']}\n\n"
        f"请调用合适的工具完成此步骤。如果不需要工具或工具不可用，直接给出分析结果。"
    )

    response = llm.invoke(step_prompt)

    return {
        "messages": [response],
        "step_idx": step_idx + 1,
    }


def tools_node_impl(state: AgentState) -> dict:
    """
    工具执行节点：由 LangGraph ToolNode 处理 LLM 的 tool_calls。
    这里使用 LangGraph 预置的 ToolNode，它会自动解析 messages 中的 tool_calls，
    调用对应工具，将结果以 ToolMessage 追加到 messages。
    """
    # ToolNode 直接从 messages 中读取 tool_calls 并执行
    tool_node = ToolNode(ALL_TOOLS)
    result = tool_node.invoke(state)
    return result


def reflection_node(state: AgentState) -> dict:
    """
    Reflection 节点：LLM 反思已执行步骤的结果质量。

    检查每个工具调用结果是否充分、可靠。
    - PASS: 所有步骤结果可靠，进入 finalize
    - RETRY: 某步骤不理想，回 executor 重试（最多 2 次）
    """
    query = state["messages"][0]["content"] if state["messages"] else ""
    messages = state.get("messages", [])

    # 收集工具执行结果
    tool_results = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_results.append(f"[{tc.get('name', 'unknown')}]: 已执行")
        elif hasattr(msg, "content") and hasattr(msg, "name") and msg.name:
            content_preview = msg.content[:200] if msg.content else ""
            tool_results.append(f"[{msg.name} 结果]: {content_preview}")

    step_results = "\n".join(tool_results) if tool_results else "（无工具执行记录）"

    prompt = REFLECTION_PROMPT.format(query=query, step_results=step_results)

    response = llm_no_tools.invoke(prompt)
    content = response.content.strip()

    verdict = "PASS"
    correction = ""
    retry_count = state.get("retry_count", 0)

    try:
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        parsed = json.loads(content)
        verdict = parsed.get("verdict", "PASS")
        correction = parsed.get("correction_advice", "")
    except (json.JSONDecodeError, IndexError):
        # 解析失败默认通过，避免阻塞流程
        verdict = "PASS"

    # 超过最大重试次数，强制通过
    if retry_count >= 2:
        verdict = "PASS"

    return {
        "reflection_notes": correction if verdict == "RETRY" else "所有步骤通过检查",
        "retry_count": retry_count + 1 if verdict == "RETRY" else retry_count,
    }


def finalize_node(state: AgentState) -> dict:
    """
    Finalize 节点：汇总所有信息，生成最终的综合检测报告。
    """
    query = state["messages"][0]["content"] if state["messages"] else ""

    # 收集所有工具执行后的文本结果
    tool_outputs = []
    for msg in state.get("messages", []):
        if hasattr(msg, "content") and hasattr(msg, "name") and msg.name:
            tool_outputs.append(f"### {msg.name}\n{msg.content}")
        elif hasattr(msg, "content") and not hasattr(msg, "tool_calls"):
            content = msg.content
            if content and len(content) > 10:
                tool_outputs.append(content)

    tool_results_text = "\n\n".join(tool_outputs[-10:])  # 最近10条
    if not tool_results_text:
        tool_results_text = "（无工具执行结果）"

    # 获取 RAG 上下文
    from tools import _call_java_rag
    rag_results = _call_java_rag(query)
    rag_text = ""
    if rag_results:
        rag_text = "\n".join([
            f"- **{r.get('category', '综合')}**: {r.get('content', '')[:200]}"
            for r in rag_results[:3]
        ])

    prompt = FINAL_REPORT_PROMPT.format(
        query=query,
        rag_context=rag_text or "（无相关知识库结果）",
        tool_results=tool_results_text,
        reflection_notes=state.get("reflection_notes", ""),
    )

    response = llm_no_tools.invoke(prompt)

    return {
        "final_report": response.content,
    }


# ---- 路由函数 ----

def should_continue(state: AgentState) -> Literal["tools", "reflection"]:
    """
    executor 之后的路由判断：
    - 如果最后一条消息包含 tool_calls → 去 tools 节点执行
    - 否则 → 去 reflection 节点反思
    """
    messages = state.get("messages", [])
    if not messages:
        return "reflection"

    last_msg = messages[-1]
    # 检查是否有待执行的 tool_calls
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "reflection"


def after_tools(state: AgentState) -> Literal["executor", "finalize"]:
    """
    tools 执行完之后的路由：
    - 如果计划还有剩余步骤 → 回 executor 继续
    - 否则 → 去 finalize 生成报告
    """
    plan = state.get("plan", [])
    step_idx = state.get("step_idx", 0)
    if step_idx < len(plan):
        return "executor"
    return "finalize"


def after_reflection(state: AgentState) -> Literal["executor", "finalize"]:
    """
    reflection 之后的路由：
    - 如果 verdict=RETRY 且未超最大次数 → 回 executor
    - 否则 → finalize
    """
    retry_count = state.get("retry_count", 0)
    if retry_count > 0 and retry_count < 2 and state.get("reflection_notes", "") not in ("", "所有步骤通过检查"):
        # 重置 step_idx 回到需要重试的步骤（简化处理：从第一步重新开始）
        return "executor"
    return "finalize"


# ---- 构建图 ----

def build_graph() -> StateGraph:
    """
    构建 LangGraph StateGraph。

    图结构:
        START → planning → executor ⇄ tools
                              ↓
                          reflection
                              ↓
                          finalize → END

    条件边说明：
      - executor → tools（如果有 tool_calls）/ reflection（如果无 tool_calls）
      - tools → executor（如果计划未完成）/ finalize（如果计划已完成）
      - reflection → executor（如果需要重试）/ finalize（如果通过）
    """
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("planning", planning_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("tools", tools_node_impl)
    workflow.add_node("reflection", reflection_node)
    workflow.add_node("finalize", finalize_node)

    # 设置入口
    workflow.set_entry_point("planning")

    # 添加边
    workflow.add_edge("planning", "executor")

    # executor 的条件路由：有 tool_calls → tools，否则 → reflection
    workflow.add_conditional_edges(
        "executor",
        should_continue,
        {"tools": "tools", "reflection": "reflection"},
    )

    # tools 执行完的条件路由
    workflow.add_conditional_edges(
        "tools",
        after_tools,
        {"executor": "executor", "finalize": "finalize"},
    )

    # reflection 后的条件路由
    workflow.add_conditional_edges(
        "reflection",
        after_reflection,
        {"executor": "executor", "finalize": "finalize"},
    )

    workflow.add_edge("finalize", END)

    # 编译图，启用 checkpoint 以支持断点续传
    memory = MemorySaver()
    compiled = workflow.compile(checkpointer=memory)

    return compiled


# 全局图实例（模块加载时编译一次，复用）
agent_graph = build_graph()
