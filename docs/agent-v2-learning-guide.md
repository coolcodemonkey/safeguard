# SafeGuard Agent v2.0 — LangGraph 多 Agent 编排引擎学习指南

> 本文档面向学习者，逐层讲解 LangGraph Agent 的设计思路、核心概念和代码实现。
> 配合阅读已有的 `agent-v2-design-doc.md`（侧重架构和改动说明），本文侧重**原理和代码**。

---

## 目录

1. [LangGraph 是什么](#1-langgraph-是什么)
2. [为什么用它替代旧版 AgentOrchestrator](#2-为什么用它替代旧版-agentorchestrator)
3. [核心概念速览](#3-核心概念速览)
4. [项目中的图结构设计](#4-项目中的图结构设计)
5. [文件逐层解读](#5-文件逐层解读)
   - [5.1 config.py — 配置层](#51-configpy--配置层)
   - [5.2 state.py — 状态层](#52-statepy--状态层)
   - [5.3 prompts.py — 提示词层](#53-promptspy--提示词层)
   - [5.4 tools.py — 工具层（核心改造）](#54-toolspy--工具层核心改造)
   - [5.5 graph.py — 图编排层（核心）](#55-graphpy--图编排层核心)
   - [5.6 main.py — 入口层](#56-mainpy--入口层)
6. [新旧对比：从"调用链"到"状态图"](#6-新旧对比从调用链到状态图)
7. [Java 侧的双模式设计](#7-java-侧的双模式设计)
8. [调试技巧](#8-调试技巧)

---

## 1. LangGraph 是什么

**一句话**：LangGraph 是一个用 **有向图** 来编排 LLM Agent 工作流的框架。

传统做法（旧版 SafeGuard）是将 Agent 调用写成**线性代码**：

```
RAG 检索 → Agent A 执行 → Agent B 执行 → 结果拼接
```

LangGraph 的做法是定义一个**状态图（StateGraph）**，每个步骤是一个**节点**，
节点之间用**边**连接，边的路由可以是**条件判断**：

```
        ┌─────────┐
        │ planning │  ← 节点：LLM 制定计划
        └────┬─────┘
             │
        ┌────▼─────┐
   ┌───►│ executor │  ← 节点：LLM 选择工具并执行
   │    └────┬─────┘
   │         │  has tool_calls?
   │    ┌────▼─────┐
   │    │  tools   │  ← 节点：执行具体的工具调用
   │    └────┬─────┘
   │         │  plan remaining?
   │         └──► 是 → 回 executor
   │              否 ↓
   │          ┌──────────┐
   │    ┌─────│reflection│  ← 节点：反思结果质量
   │    │     └────┬─────┘
   │    │          │
   │    │     ┌────▼─────┐
   │    └─────│ finalize  │  ← 节点：生成最终报告
   │   RETRY  └──────────┘
   │              │ PASS
   └──────────────┘
```

关键优势：

- **条件路由**：不是固定顺序，而是根据 LLM 的输出动态决定下一步
- **循环**：ReAct 的 Think→Act→Observe 循环天然适合图结构
- **状态持久化**：每一步的状态被 checkpoint 保存，中断后可恢复
- **可视化**：图结构一目了然，比翻代码更直观

---

## 2. 为什么用它替代旧版 AgentOrchestrator

旧版的问题：

```java
// 旧版 AgentOrchestrator.execute() 是固定的三阶段
CompletableFuture<List<RagQueryResult>> ragFuture = ...;  // 阶段A
CompletableFuture<CoTResult> cotFuture = ...;              // 阶段A（并行）
CompletableFuture<List<ReActThought>> reactFuture = ...;   // 阶段A（并行）
CompletableFuture.allOf(ragFuture, cotFuture, reactFuture).get(timeout);

for (String agentType : agents) {
    futures.put(agentType, ...);  // 阶段B：Agent 并行执行
}

String finalResult = mergeResults(...);  // 阶段C：聚合
```

这段代码的局限性：

| 局限 | 表现 |
|------|------|
| 无法在步骤间加入反思 | 5 个 Agent 跑完直接拼结果，不知道某一步是否出错 |
| 无法动态调整工具选择 | `parseAction()` 用正则解析 LLM 输出，边界情况多 |
| 无法灵活增加工作流 | 加一个"先 A 后 B，A 失败则 C"的逻辑要改大量代码 |
| 无法断点恢复 | 执行到一半服务挂了，从头再来 |

LangGraph 版本对应地解决了这些问题——每个节点是纯函数，边定义了路由规则，状态贯穿全图。

---

## 3. 核心概念速览

LangGraph 有四个核心概念，对应本项目中的实现：

### 3.1 State（状态）

一个 `TypedDict`，贯穿整个图。所有节点读它、写它。

```python
# state.py
class AgentState(TypedDict):
    messages: Annotated[List[Dict], add]   # 对话历史（add = 追加而非覆盖）
    plan: List[Dict]                        # 执行计划
    step_idx: int                           # 当前步骤
    tool_results: Annotated[List[Dict], add] # 工具执行结果
    reflection_notes: str                   # 反思笔记
    retry_count: int                        # 重试次数
    final_report: str                       # 最终报告
    session_id: str                         # 会话 ID
    # ...
```

注意 `Annotated[List, add]`：这告诉 LangGraph "每次节点返回这个字段时，**追加**到已有列表，而不是覆盖"。对话历史天然需要累加。

### 3.2 Node（节点）

一个 Python 函数，接收 `state`，返回 `dict`（要更新的字段）。

```python
def planning_node(state: AgentState) -> dict:
    # 读取 state，调 LLM，返回计划
    return {"plan": [...], "step_idx": 0}
```

### 3.3 Edge（边）

普通边：`workflow.add_edge("A", "B")` → A 执行完必定去 B。

条件边：根据 state 动态决定下一步。

```python
workflow.add_conditional_edges(
    "executor",           # 从哪个节点出发
    should_continue,      # 决策函数，返回字符串
    {"tools": "tools", "reflection": "reflection"}  # 映射表
)
```

### 3.4 Checkpoint（检查点）

LangGraph 自动在每步保存 state。`MemorySaver` 保存在内存中，`SqliteSaver` 保存在磁盘。后续从同一个 `thread_id` 恢复时自动从上次断点继续。

---

## 4. 项目中的图结构设计

```
START
  │
  ▼
┌─────────┐
│planning │  LLM 制定执行计划（JSON）
└────┬────┘
     │ 固定边
     ▼
┌─────────┐
│executor │  LLM（bind_tools）按计划步骤执行
└───┬─┬───┘
    │ │
    │ └────────── 有 tool_calls? ──→ ┌───────┐
    │                               │ tools  │ ToolNode 自动执行
    │                               └───┬───┘
    │                                   │ 计划还有步骤? → executor（循环）
    │                                   │ 计划已完成   → finalize
    │
    └──────────── 无 tool_calls? ──→ ┌───────────┐
                                    │reflection │ LLM 反思结果
                                    └─────┬─────┘
                                          │
                              ┌───────────┴───────────┐
                              │                       │
                          verdict=PASS           verdict=RETRY
                              │                  （且 retry<2）
                              ▼                       │
                         ┌─────────┐                  │
                         │finalize │←─────────────────┘
                         └────┬────┘  回 executor 重试
                              │
                              ▼
                             END
```

**五次 LLM 调用（最多）**：

| 次序 | 节点 | LLM 做什么 | 用哪个 LLM 实例 |
|------|------|-----------|----------------|
| 1 | planning | 读用户请求，输出执行计划 JSON | `llm_no_tools`（不带工具） |
| 2~N | executor | 按计划步骤，自主决定调哪个工具 | `llm`（bind_tools，带工具） |
| +1 | reflection | 检查所有工具结果是否可靠 | `llm_no_tools` |
| +1 | finalize | 汇总所有信息生成报告 | `llm_no_tools` |

**两个 LLM 实例的区别**：

```python
# graph.py
# 带工具的 LLM — executor 节点使用，LLM 可返回 tool_calls
llm = ChatOpenAI(...).bind_tools(ALL_TOOLS)

# 不带工具的 LLM — planning / reflection / finalize 使用
llm_no_tools = ChatOpenAI(...)
```

---

## 5. 文件逐层解读

### 5.1 config.py — 配置层

```python
# 文件：agent-service/config.py
import os

class Config:
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_API_URL: str = os.getenv("LLM_API_URL", "https://api.sophnet.com/v1/chat/completions")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "DeepSeek-V4-Flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    JAVA_BACKEND_URL: str = os.getenv("JAVA_BACKEND_URL", "http://localhost:8080")
    AGENT_SERVICE_PORT: int = int(os.getenv("AGENT_SERVICE_PORT", "8000"))
    MAX_REACT_STEPS: int = int(os.getenv("MAX_REACT_STEPS", "5"))
```

**设计要点**：环境变量名与 Java `application.yml` 保持一致（如 `LLM_API_KEY`），确保两者读同一套配置。`dotenv` 允许本地 `.env` 文件覆盖。

### 5.2 state.py — 状态层

```python
# 文件：agent-service/state.py
from typing import TypedDict, Annotated, Optional, List, Dict, Any
from operator import add

class AgentState(TypedDict):
    # ── 对话历史 ──
    # Annotated[List, add] 表示节点返回的 messages 会追加到已有列表
    messages: Annotated[List[Dict[str, Any]], add]

    # ── Planning 阶段产出 ──
    # plan 是 JSON 数组：[{"step":1,"task":"...","tool":"search_knowledge"}, ...]
    plan: List[Dict[str, str]]

    # ── 执行进度 ──
    step_idx: int          # 当前执行到 plan 的第几步，-1 表示未开始
    retry_count: int       # 当前重试次数，reflection 判定 RETRY 时 +1

    # ── 工具执行结果 ──
    tool_results: Annotated[List[Dict[str, Any]], add]  # 累加

    # ── Reflection 产出 ──
    reflection_notes: str  # "所有步骤通过检查" 或修正建议文本

    # ── 最终产出 ──
    final_report: str      # Markdown 格式的综合报告

    # ── 会话和模式 ──
    session_id: str
    mode: str              # ANALYSIS / SIMULATION / MULTI_MODAL
    file_path: Optional[str]
    file_type: Optional[str]
```

**设计要点**：

- `messages` 字段用 `add` 操作符，因为 LangGraph ToolNode 每次执行工具后会自动追加 `ToolMessage`，如果用覆盖模式会丢失历史
- `plan` 是普通字段（覆盖），因为每次 planning 节点重新生成完整计划
- `step_idx` 每次 executor 执行后 +1，驱动图在 executor→tools→executor 之间循环

### 5.3 prompts.py — 提示词层

包含 5 个 Prompt 模板，每个对应图中的一个节点或工具：

```python
# PLANNING_PROMPT — 用于 planning_node
# 要点：要求 LLM 输出纯 JSON，不包含解释文字
# 输入：{query}, {tool_descriptions}, {context_type}

# REFLECTION_PROMPT — 用于 reflection_node
# 要点：要求 LLM 输出 JSON {"verdict":"PASS"|"RETRY","failed_steps":[...],"correction_advice":"..."}

# FINAL_REPORT_PROMPT — 用于 finalize_node
# 要点：要求 LLM 输出 Markdown，包含检测概述/风险分析/可疑特征/知识依据/防范建议

# REACT_SYSTEM_PROMPT — 用于 analyze_text 工具
# 要点：限定 LLM 输出 JSON，解析时代码更健壮

# SIMULATION_SYSTEM_PROMPT — 用于模拟诈骗场景（后续扩展）
```

**设计要点**：所有需要结构化输出的 Prompt 都要求 JSON 格式，并在解析时处理 ` ```json``` ` 包裹——这是 LLM 常见的遗漏行为，必须在代码中兼容。

### 5.4 tools.py — 工具层（核心改造）

这是新旧版本差异最大的地方。旧版用正则解析 `Action: XXX`，新版用 LangChain `@tool` + Function Calling。

#### 旧版做法（ReActService.java，第 210 行附近）

```java
// 旧版：正则 + 关键字匹配
private String parseAction(String thought) {
    for (String line : thought.split("\n")) {
        if (line.startsWith("Action:") && line.length() > 7) {
            return line.substring(7).trim();
        }
    }
    // 回退——极其脆弱
    if (lower.contains("搜索")) return "SEARCH_KNOWLEDGE";
    if (lower.contains("音频")) return "DETECT_AUDIO";
    if (lower.contains("结论")) return "FINISH";
    return "ANALYZE";
}
```

如果 LLM 输出"我建议搜索知识库"而不是 `Action: SEARCH_KNOWLEDGE`，这段代码就匹配不到。`lower.contains("搜索")` 是最后一个兜底，但很容易误触发（比如用户输入里就包含"搜索"两个字）。

#### 新版做法（tools.py）

```python
# 新版：@tool 装饰器 → LLM 返回结构化 tool_calls
@tool
def search_knowledge(query: str) -> str:
    """
    搜索反诈知识库，获取与查询相关的诈骗类型、防范建议等参考信息。
    当需要查询具体诈骗知识、法律法规、防范技巧时使用此工具。
    """
    results = _call_java_rag(query)    # HTTP 调 Java 后端 RAG API
    # ... 格式化返回 ...

# 在 graph.py 中绑定工具
llm = ChatOpenAI(...).bind_tools(ALL_TOOLS)
```

LLM 收到 Prompt 后不会输出 `Action: SEARCH_KNOWLEDGE`，而是直接返回 OpenAI 格式的 `tool_calls`：

```json
{
  "tool_calls": [{
    "id": "call_abc123",
    "type": "function",
    "function": {
      "name": "search_knowledge",
      "arguments": "{\"query\": \"刷单诈骗有哪些特征\"}"
    }
  }]
}
```

LangGraph 的 `ToolNode` 自动解析这个结构，找到 `search_knowledge` 函数，传入参数，执行，返回结果。

**为什么这更可靠**：
- LLM 被 API 强制输出结构化 JSON（`tool_choice="auto"`），不会出现格式偏差
- 参数类型被 `@tool` 的类型注解约束（`query: str`），LLM 知道该传什么
- 工具描述自动注入 Prompt，不需要手动拼 Markdown

**四个工具一览**：

| 工具 | 调用路径 | 说明 |
|------|---------|------|
| `search_knowledge` | HTTP → Java `GET /api/rag/query?q=...` | 复用自研 RAG 引擎 |
| `analyze_text` | 内部调 LLM + RAG 上下文 | 纯文本诈骗分析 |
| `detect_audio_file` | HTTP → Python Flask `localhost:5000/audio/detect` | Wav2Vec2 音频检测 |
| `detect_video_file` | HTTP → Python Flask `localhost:5002/api/detect/video` | XceptionNet 视频检测 |

**上下文感知过滤**：

```python
def get_tool_descriptions(context_type: Optional[str] = None) -> str:
    if context_type == "text":
        tools = [t for t in ALL_TOOLS if t.name in ("search_knowledge", "analyze_text")]
    elif context_type == "audio":
        tools = [t for t in ALL_TOOLS if t.name != "detect_video_file"]
    # ...
```

纯文本场景下，音视频工具不被注入 Prompt，LLM 自然不会错误调用不相关的工具。

### 5.5 graph.py — 图编排层（核心）

这是整个系统的中枢。逐节点解读。

#### 5.5.1 图的构建入口

```python
def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # 注册 5 个节点
    workflow.add_node("planning", planning_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("tools", tools_node_impl)
    workflow.add_node("reflection", reflection_node)
    workflow.add_node("finalize", finalize_node)

    # 入口
    workflow.set_entry_point("planning")

    # 固定边
    workflow.add_edge("planning", "executor")

    # 条件边 1：executor → tools 或 reflection
    workflow.add_conditional_edges(
        "executor", should_continue,
        {"tools": "tools", "reflection": "reflection"}
    )

    # 条件边 2：tools → executor（循环）或 finalize（结束循环）
    workflow.add_conditional_edges(
        "tools", after_tools,
        {"executor": "executor", "finalize": "finalize"}
    )

    # 条件边 3：reflection → executor（重试）或 finalize（通过）
    workflow.add_conditional_edges(
        "reflection", after_reflection,
        {"executor": "executor", "finalize": "finalize"}
    )

    workflow.add_edge("finalize", END)

    # 编译，启用 checkpoint（后续可换 SqliteSaver）
    return workflow.compile(checkpointer=MemorySaver())
```

**设计要点**：

- 三条条件边分别处理三种决策："LLM 要调工具了吗？""计划执行完了吗？""结果需要重试吗？"
- `MemorySaver` 是内存级 checkpoint，适合开发。生产环境可换 `SqliteSaver` 做磁盘持久化
- 图编译后是**无状态的 DAG**，每次执行从 checkpoint 加载 state

#### 5.5.2 planning_node — 制定计划

```python
def planning_node(state: AgentState) -> dict:
    query = state["messages"][0]["content"]
    tool_desc = get_tool_descriptions(state.get("file_type", "text"))
    prompt = PLANNING_PROMPT.format(query=query, tool_descriptions=tool_desc, ...)

    response = llm_no_tools.invoke(prompt)  # 不用工具，纯推理
    content = response.content.strip()

    # 解析 JSON（兼容 ```json``` 包裹）
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0]
    plan = json.loads(content).get("plan", [])

    return {"plan": plan, "step_idx": 0, "retry_count": 0}
```

**为什么不用 bind_tools 的 LLM**：planning 阶段 LLM 不需要调工具——它只需要输出一份计划 JSON。用 `llm_no_tools` 避免 LLM 误调工具。

**JSON 解析的防御性处理**：LLM 经常在 JSON 外面包 ` ```json ``` `，代码必须在 `json.loads` 之前剥离。

#### 5.5.3 executor_node — LLM 按步执行

```python
def executor_node(state: AgentState) -> dict:
    plan = state.get("plan", [])
    step_idx = state.get("step_idx", 0)

    if step_idx >= len(plan):       # 计划执行完毕
        return {"step_idx": step_idx}

    current_step = plan[step_idx]
    if current_step.get("tool") == "finalize":
        return {"step_idx": len(plan)}  # 跳过，直接结束

    step_prompt = f"## 当前任务\n{current_step['task']}\n推荐工具: {current_step['tool']}"
    response = llm.invoke(step_prompt)  # ← 关键：bind_tools 的 LLM

    return {"messages": [response], "step_idx": step_idx + 1}
```

**关键机制**：`llm.invoke()` 返回的 `response` 可能包含 `tool_calls`（如果 LLM 决定调工具）或普通文本（如果 LLM 认为不需要工具）。`should_continue()` 函数检查 `messages[-1]` 有无 `tool_calls` 来决定路由。

#### 5.5.4 tools_node_impl — 工具执行

```python
def tools_node_impl(state: AgentState) -> dict:
    tool_node = ToolNode(ALL_TOOLS)  # LangGraph 预置组件
    result = tool_node.invoke(state) # 自动解析 tool_calls → 执行 → ToolMessage
    return result
```

**LangGraph 的 ToolNode 做了什么**：

1. 读 `state["messages"]` 最后一条消息
2. 发现 `tool_calls: [{"function": {"name": "search_knowledge", "arguments": "{...}"}}]`
3. 在 `ALL_TOOLS` 中找到 `search_knowledge` 函数
4. 解析 `arguments` JSON → 传入函数 → 获取返回值
5. 将返回值包装为 `ToolMessage`，追加到 `messages`

这一切都是自动的，不需要手动写 `if action == "SEARCH_KNOWLEDGE": ragTool.execute(...)`。

#### 5.5.5 reflection_node — 反思纠错

```python
def reflection_node(state: AgentState) -> dict:
    # 收集所有工具执行结果
    tool_results = []
    for msg in state.get("messages", []):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_results.append(f"[{tc.get('name')}]: 已执行")
        elif hasattr(msg, "content") and hasattr(msg, "name") and msg.name:
            tool_results.append(f"[{msg.name} 结果]: {msg.content[:200]}")

    prompt = REFLECTION_PROMPT.format(query=..., step_results="\n".join(tool_results))
    response = llm_no_tools.invoke(prompt)

    # 解析 verdict
    parsed = json.loads(response.content)
    verdict = parsed.get("verdict", "PASS")
    retry_count = state.get("retry_count", 0)

    if retry_count >= 2:
        verdict = "PASS"  # 最多重试 2 次，超过强制通过

    return {
        "reflection_notes": parsed.get("correction_advice", ""),
        "retry_count": retry_count + 1 if verdict == "RETRY" else retry_count,
    }
```

**设计要点**：
- **重试上限 2 次**：避免无限循环耗尽 API 配额
- **PASS 不增加 retry_count**：只在 RETRY 时 +1，避免误判
- **结果格式化**：工具结果截断到 200 字符，避免 Prompt 过长

#### 5.5.6 三条条件边的决策函数

```python
def should_continue(state: AgentState) -> Literal["tools", "reflection"]:
    """executor 之后：有 tool_calls? → tools : reflection"""
    messages = state.get("messages", [])
    last_msg = messages[-1] if messages else None
    if last_msg and hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "reflection"

def after_tools(state: AgentState) -> Literal["executor", "finalize"]:
    """tools 之后：计划还有步骤? → executor : finalize"""
    return "executor" if state.get("step_idx", 0) < len(state.get("plan", [])) else "finalize"

def after_reflection(state: AgentState) -> Literal["executor", "finalize"]:
    """reflection 之后：需要重试? → executor : finalize"""
    retry = state.get("retry_count", 0)
    notes = state.get("reflection_notes", "")
    # 仅当 retry_count>0 且 <2 且 reflection 明确给出修正建议时才重试
    if 0 < retry < 2 and notes and notes != "所有步骤通过检查":
        return "executor"
    return "finalize"
```

### 5.6 main.py — 入口层

FastAPI 应用，3 个 SSE 端点 + 1 个 health 端点。

```python
@app.post("/api/agent/analyze")
async def analyze(request: AnalyzeRequest):
    return StreamingResponse(
        run_agent_stream(query=..., session_id=..., mode=...),
        media_type="text/event-stream",
    )
```

`run_agent_stream` 是核心——它调用 `agent_graph.astream_events()` 获取 LangGraph 每一步的执行事件，转为 SSE 事件推给前端：

```python
async for event in agent_graph.astream_events(initial_state, config, version="v2"):
    if event["event"] == "on_tool_start":
        yield sse_event("tool_start", {"tool": event["name"]})
    elif event["event"] == "on_tool_end":
        yield sse_event("tool_end", {"tool": event["name"], "output": ...})
    # ...
```

**SSE 事件类型一览**：

| 事件 | 触发时机 | 前端可展示 |
|------|---------|-----------|
| `node_start` | 节点开始执行 | "正在制定计划..." / "正在分析..." |
| `token` | LLM 流式输出 token | 逐字显示推理过程 |
| `tool_start` | 工具开始调用 | "正在检索知识库..." |
| `tool_end` | 工具返回结果 | 显示检索到的内容 |
| `node_end` | 节点执行完成 | 时间线推进 |
| `done` | 全部完成 | 显示最终报告 |
| `error` | 异常 | 显示错误信息 |

---

## 6. 新旧对比：从"调用链"到"状态图"

| 维度 | 旧版 Java AgentOrchestrator | 新版 Python LangGraph |
|------|---------------------------|----------------------|
| **代码结构** | 一个 200 行方法，内嵌 CompletableFuture | 5 个独立节点函数 + 3 个路由函数 |
| **执行模式** | 固定三阶段，硬编码并行 | 条件路由，LLM 输出决定下一步 |
| **工具调用** | 正则解析 `Action: XXX` → 关键字回退 | OpenAI Function Calling，100% 结构化 |
| **纠错** | 无 | Reflection 反思 + 最多 2 次重试 |
| **状态管理** | 无持久化，重启丢失 | LangGraph checkpoint，可断点恢复 |
| **流式输出** | 无 | SSE 事件流，前端实时可视化 |
| **可扩展性** | 加工作流需改 Orchestrator | 加新节点和边即可 |
| **可测试性** | 依赖 Spring 容器 | 每个节点是纯函数，可独立单测 |

---

## 7. Java 侧的双模式设计

Java `AgentController` 实现了**透明代理 + 自动降级**：

```java
@PostMapping("/analyze")
public ResponseEntity<?> analyze(@RequestBody OrchestratorRequest request) {
    // 优先：转发到 Python Agent Service
    if (isAgentServiceAvailable()) {
        return forwardJsonStream("/api/agent/analyze", buildForwardBody(request));
    }
    // 降级：旧的 Java Orchestrator
    return ResponseEntity.ok(Result.success(orchestrator.execute(request)));
}
```

`forwardJsonStream` 的实现要点：

- 用 `RestTemplate.execute()` 的 `RequestCallback` + `ResponseExtractor` 模式
- `RequestCallback` 将 JSON body 写入请求输出流
- `ResponseExtractor` 以 8KB 缓冲字节级透传上游 SSE 流
- 不将整个响应加载到内存，适合长连接 SSE

降级是自动的——每次请求前调 `/health` 探活 Python 服务，不通就用旧版。运维不需要手动切换。

---

## 8. 调试技巧

### 8.1 单独运行 Python Agent 服务

```bash
cd agent-service
cp .env.example .env          # 填入 LLM_API_KEY
pip install -r requirements.txt
python main.py                 # 端口 8000

# 测试
curl -X POST http://localhost:8000/api/agent/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text":"我是淘宝客服，您的订单异常需要退款"}'
```

返回 SSE 流，可以看到每一步的 `node_start` / `tool_start` / `tool_end` / `done` 事件。

### 8.2 查看 LangGraph 图结构

```python
# 在 graph.py 末尾加入
if __name__ == "__main__":
    from IPython.display import Image, display
    display(Image(agent_graph.get_graph().draw_mermaid_png()))
```

会输出一张 Mermaid 图，展示所有节点和边。

### 8.3 检查当前使用的模式

```bash
curl http://localhost:8080/api/agent/health
# {"data":{"active":"python_langgraph","java_orchestrator":"available",...}}
```

### 8.4 强制使用旧版（调试用）

停掉 Python 服务：

```bash
# 什么都不做——Python 服务不启动，Java 自动降级
```

或通过 health 端点确认：

```bash
curl http://localhost:8080/api/agent/health
# {"data":{"active":"java_orchestrator","python_langgraph":"unavailable",...}}
```

---

## 附录：文件索引

| 文件 | 作用 | 关键行数 |
|------|------|---------|
| `agent-service/config.py` | 环境变量配置 | ~20 |
| `agent-service/state.py` | AgentState 定义 | ~25 |
| `agent-service/prompts.py` | 5 个 Prompt 模板 | ~120 |
| `agent-service/tools.py` | 4 个 @tool + HTTP 调用封装 | ~200 |
| `agent-service/graph.py` | LangGraph StateGraph 构建 + 5 节点 + 3 路由 | ~300 |
| `agent-service/main.py` | FastAPI + SSE 流式端点 | ~240 |
| `backend/.../AgentController.java` | Java 双模式入口 | ~295 |
| `backend/.../MemoryController.java` | 记忆检索 REST API | ~75 |

> **下一篇建议**：阅读 `agent-v2-design-doc.md` 了解架构层面的改动说明和简历描述建议。
