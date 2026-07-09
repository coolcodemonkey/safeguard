# SafeGuard Agent v2.0 — LangGraph 多 Agent 编排引擎改造文档

> 改造日期：2026-07-07  
> 改造范围：新增 Python LangGraph Agent Service，改造 Java AgentController，新增 MemoryController  
> 存量影响：旧版 Java AgentOrchestrator / CoTService / ReActService / Agent 实现全部保留作为降级路径

---

## 一、改造动机与目标

### 1.1 旧版架构的四个核心问题

| 问题 | 旧版表现 | 面试影响 |
|------|---------|----------|
| **工具调用不可靠** | ReActService 用正则解析 LLM 输出的 `Action: XXX`，回退到关键字 `if lower.contains("搜索")` | LLM 输出格式不稳定时解析失败率高，面试官一问就穿帮 |
| **无规划与反思** | 固定三阶段流水线（RAG→Agent执行→聚合），没有 Planning 和自我纠错 | Agent 看起来像 if-else 串行调用，不像智能体 |
| **编排无灵活性** | 硬编码的三阶段顺序执行，无法条件分支/循环/重试 | 加新工作流就得改 Orchestrator 代码 |
| **推理过程黑盒** | 最终只输出 Markdown 报告，前端看不到推理过程 | 演示时无法展示 Agent "思考"能力 |

### 1.2 改造目标

- **原生 Function Calling**：DeepSeek API 兼容 OpenAI tool_choice，LLM 自主选工具，100% 可解析
- **Plan-Execute-Reflect 闭环**：Planning 制定计划 → Executor 执行 → Reflection 反思纠错 → Finalize 生成报告
- **图式编排**：LangGraph StateGraph 的条件路由，支持循环重试和分支
- **流式推理可视化**：SSE 推流，前端实时看到 Thought → Action → Observation
- **零破坏性**：旧版代码完整保留，Python 服务挂了自动降级

---

## 二、整体架构

```
                         前端 / 微信小程序
                              │
                              ▼
                  ┌──────────────────────┐
                  │  Java Spring Boot    │
                  │  (8080)              │
                  │                      │
                  │  AgentController ────┼─── Python 可用？
                  │      │               │       │
                  │      ├─ YES ────────►│  agent-service/
                  │      │   SSE 转发    │  (8000)
                  │      │               │       │
                  │      │               │  LangGraph StateGraph
                  │      │               │   ├─ planning
                  │      │               │   ├─ executor ⇄ tools
                  │      │               │   ├─ reflection
                  │      │               │   └─ finalize
                  │      │               │
                  │      └─ NO ────────► │  降级到旧版
                  │         降级         │  AgentOrchestrator
                  │                      │
                  │  RAGController       │
                  │  MemoryController ◄──┼─── Python 通过 HTTP
                  │  DetectionService    │     调用 Java API
                  └──────────────────────┘
```

---

## 三、文件清单与职责

### 3.1 新增文件（Python 侧，8 个）

#### `agent-service/config.py` — 配置中心

通过 `os.getenv()` 读取环境变量，与 Java `application.yml` 共享变量命名规范（如 `LLM_API_KEY`、`LLM_MODEL`），确保两者读取同一套配置。

#### `agent-service/state.py` — 图状态定义

LangGraph 的 `AgentState` TypedDict。包含 `messages`（对话历史，用 `Annotated[List, add]` 实现增量追加）、`plan`（执行计划）、`step_idx`（当前步骤）、`tool_results`（工具执行结果）、`reflection_notes`（反思笔记）、`retry_count`（重试次数）、`final_report`（最终报告）。

是整张图的"全局黑板"——所有节点通过读写 state 传递上下文。

#### `agent-service/prompts.py` — 提示词模板

| 模板 | 用途 | 对应旧版 |
|------|------|----------|
| `PLANNING_PROMPT` | LLM 制定结构化执行计划（JSON） | **新增** |
| `REFLECTION_PROMPT` | LLM 反思结果质量，PASS/RETRY | **新增** |
| `FINAL_REPORT_PROMPT` | 汇总生成综合报告 | 原 `AgentOrchestrator.mergeResults()` 的部分逻辑 |
| `REACT_SYSTEM_PROMPT` | 文本分析的 System Prompt | 原 `ReActService.callLLM()` 中的硬编码 system prompt |
| `SIMULATION_SYSTEM_PROMPT` | 模拟诈骗场景的角色设定 | 原 `KnowledgeController` 中的 `ScamScenario` |

#### `agent-service/tools.py` — 工具层（核心改进点）

##### 设计策略：LangChain `@tool` + 原生 Function Calling

旧版 ReActService 将工具描述拼成 Markdown 文本注入 Prompt，再正则解析 LLM 输出的 `Action: XXX`。

新版使用 LangChain 的 `@tool` 装饰器定义工具，每个工具的 docstring 即为 LLM 可见的描述。LLM 通过 `bind_tools(ALL_TOOLS)` 绑定工具，返回 `tool_calls` 结构——这是 **OpenAI/DeepSeek API 原生支持的 function calling 格式**：

```python
# graph.py 中
llm = ChatOpenAI(...).bind_tools(ALL_TOOLS)
```

LLM 返回的 `tool_calls` 是 100% 结构化的 JSON，无需正则解析，不会出现旧版在 `if lower.contains("搜索")` 时丢失边界情况的问题。

##### 四个工具

| 工具 | 名称 | 底层调用 |
|------|------|----------|
| `search_knowledge` | 知识库检索 | HTTP GET → Java RAGController `/api/rag/query` |
| `analyze_text` | 文本诈骗分析 | 内部调 LLM + RAG 上下文 |
| `detect_audio_file` | 音频伪造检测 | HTTP POST → Python Flask `localhost:5000/audio/detect` |
| `detect_video_file` | 视频换脸检测 | HTTP POST → Python Flask `localhost:5002/api/detect/video` |

##### 上下文感知过滤

`get_tool_descriptions(context_type)` 根据场景过滤工具列表，text 场景不暴露音视频工具，避免 LLM 在不适用场景下错误调用。与旧版 `ToolRegistry.buildToolDescriptions()` 功能对齐。

#### `agent-service/graph.py` — LangGraph 编排引擎（核心）

##### 图结构

```
START
  │
  ▼
[planning] ─── LLM 制定执行计划（JSON）
  │
  ▼
[executor] ─── LLM 按计划步骤自主选择并调用工具
  │     ▲
  │     │  (conditional edge: 有 tool_calls → tools)
  │     │
  ▼     │
[tools] ──┘  LangGraph ToolNode 自动解析并执行 tool_calls
  │
  │  (conditional edge: 计划未完成 → executor)
  │
  ▼
[reflection] ─── LLM 反思所有步骤的结果质量
  │
  ├── PASS ─────→ [finalize] ─── 生成综合 Markdown 报告 → END
  │
  └── RETRY ───→ [executor] （最多2次重试）
```

##### 五个节点

| 节点 | 函数 | 逻辑 |
|------|------|------|
| `planning` | `planning_node()` | 调用不带 tool 的 LLM，解析返回的 JSON 计划，写入 `state["plan"]` |
| `executor` | `executor_node()` | 调用 `bind_tools` 的 LLM，传入当前步骤描述。LLM 自主决定调哪个工具或直接回复 |
| `tools` | `tools_node_impl()` | 使用 LangGraph 预置 `ToolNode(ALL_TOOLS)` 自动解析 messages 中的 `tool_calls` 并执行 |
| `reflection` | `reflection_node()` | 收集所有工具执行结果，调 LLM 判断质量。PASS 则进 finalize，RETRY 且 `retry_count < 2` 则回 executor |
| `finalize` | `finalize_node()` | 汇总 RAG + 工具结果 + 反思笔记，生成 Markdown 格式的综合报告 |

##### 三条条件边

| 条件函数 | 判断依据 | 分支 |
|----------|---------|------|
| `should_continue()` | `messages[-1]` 有无 `tool_calls` | 有 → `tools`；无 → `reflection` |
| `after_tools()` | `plan` 是否还有未执行步骤 | 有 → `executor`；无 → `finalize` |
| `after_reflection()` | reflection verdict + retry_count | RETRY 且 <2 次 → `executor`；否则 → `finalize` |

##### Checkpoint

图编译时启用 `MemorySaver`，每个步骤的状态自动持久化到内存。后续可替换为 `SqliteSaver` 实现磁盘级断点续传。

```python
memory = MemorySaver()
compiled = workflow.compile(checkpointer=memory)
```

##### 与旧版 AgentOrchestrator 的关键差异

| 维度 | 旧版 | 新版 |
|------|------|------|
| 编排方式 | 固定三阶段顺序执行 | LangGraph 条件路由 + 循环 |
| 工具调用 | 文本解析 `Action: XXX` | Function Calling `tool_calls` |
| 规划 | 无（用户指定 requiredAgents） | LLM 自主制定执行计划 |
| 纠错 | 无 | Reflection 反思 + 最多 2 次重试 |
| 流式输出 | 无 | SSE 事件流 |
| 断点续传 | 无 | LangGraph checkpoint |

#### `agent-service/main.py` — FastAPI 入口

三个核心端点，全部返回 `text/event-stream`（SSE）：

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/agent/analyze` | POST | 通用多模态分析（兼容旧版 OrchestratorRequest） |
| `/api/agent/analyze/text` | POST | 纯文本分析（兼容旧版 text 端点） |
| `/api/agent/detect` | POST | 音视频文件检测（兼容旧版 multipart 端点） |
| `/health` | GET | 健康检查 |

SSE 事件类型：

| 事件 | 含义 |
|------|------|
| `node_start` | 节点开始执行（planning/executor/tools/reflection/finalize） |
| `node_end` | 节点执行完成 |
| `tool_start` | 工具开始调用 |
| `tool_end` | 工具返回结果（含 500 字截断内容） |
| `token` | LLM 流式输出的单个 token |
| `done` | 全部完成，含 `final_report` 和 `processing_time_ms` |
| `error` | 执行异常 |

### 3.2 新增文件（Java 侧，1 个）

#### `MemoryController.java` — 记忆检索 REST API

暴露两个端点供 Python Agent 调用：

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/memory/retrieve` | POST | 调用 `MemoryService.retrieveRelevantMemory(sessionId, query)`，返回 STM+LTM 混合记忆列表 |
| `/api/memory/store` | POST | 调用 `MemoryService.addShortTerm(sessionId, role, content, tags)`，持久化分析结果 |

### 3.3 修改文件（Java 侧，1 个）

#### `AgentController.java` — 双模式入口

##### 设计策略：透明代理 + 自动降级

`AgentController` 在每次请求前先调 `isAgentServiceAvailable()` 探活 Python 服务：

- **Python 可用**：将请求转发到 `agent-service/`，以 `StreamingResponseBody` 透明转发 SSE 流给前端
- **Python 不可用**：回退到旧版 `AgentOrchestrator.execute()`，存量代码完整无影响

降级是**自动**的——运维不需要手动切换，Python 服务启动后自动接管，挂了自动回退。

##### 新增健康检查端点

`GET /api/agent/health` 返回当前使用的模式：

```json
{
  "data": {
    "java_orchestrator": "available",
    "python_langgraph": "available",
    "active": "python_langgraph"
  }
}
```

---

## 四、与旧版代码的关系

| 旧版文件 | 状态 | 说明 |
|----------|------|------|
| `AgentOrchestrator.java` | 保留 | Python 不可用时的降级路径 |
| `CoTService.java` | 保留 | RAGController 仍直接使用，不受影响 |
| `ReActService.java` | 保留 | RAGController 仍直接使用，不受影响 |
| `TextAnalysisAgent.java` 等 5 个 Agent | 保留 | AgentOrchestrator 降级时使用 |
| `AudioDetectionTool.java` / `VideoDetectionTool.java` / `RAGTool.java` | 保留 | 同上 |
| `RAGService.java` | 不变 | Python 通过 HTTP 调用 |
| `MemoryService.java` | 不变 | 新增 MemoryController 对外暴露 |
| `RAGController.java` | 不变 | Python 调用已有接口 |
| `DetectionService.java` | 不变 | Python 直接调 Flask |

---

## 五、启动流程

```bash
# 1. 配置环境变量
cd agent-service
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY

# 2. 安装 Python 依赖
pip install -r requirements.txt

# 3. 启动 Python Agent Service（端口 8000）
python main.py

# 4. 启动 Java 后端（端口 8080，正常启动即可，不需要额外配置）
cd backend && mvn spring-boot:run

# 5. 验证
curl http://localhost:8000/health
# → {"status":"ok","service":"SafeGuard Agent Service","version":"2.0.0"}

curl http://localhost:8080/api/agent/health
# → {"data":{"active":"python_langgraph",...}}
```

---

## 六、预期效果

| 维度 | 改造前 | 改造后 |
|------|--------|--------|
| 工具调用可靠性 | 正则解析，边界情况多 | Function Calling，100% 结构化 |
| 推理智能度 | 固定 5 步循环，无规划无反思 | Planning → Execute → Reflect 闭环 |
| 编排灵活性 | 硬编码三阶段 | 条件路由 + 循环重试 |
| 推理可视化 | 黑盒，仅最终报告 | SSE 流式，每步可见 |
| 断点续传 | 不支持 | LangGraph checkpoint 就绪 |
| 服务稳定性 | 单点 | 双模式自动降级 |
| 简历竞争力 | 自研但粗糙 | LangGraph + Function Calling + 自研 RAG |

---

## 七、简历描述参考

> **SafeGuard v2.0 — 基于 LangGraph 的 Plan-Execute-Reflect 多 Agent 反诈骗系统**
>
> - 使用 **LangGraph StateGraph** 构建多 Agent 编排引擎，实现 Planning → Executor → Reflection → Finalize 的推理闭环，支持条件路由、循环重试和断点续传
> - 基于 DeepSeek 原生 **Function Calling**（tool_choice=auto）实现工具自主调用，LLM 根据查询内容自主选择知识检索、文本分析、音频检测、视频检测等 4+ 工具，零文本解析错误
> - 自研 RAG 检索引擎作为底层知识支撑：混合切块 + BGE-M3 嵌入 + Cross-encoder 重排 + 多因子融合 + 三级优雅降级
> - **双模式架构**：Java Spring Boot 网关 + Python LangGraph 编排引擎，Python 不可用时自动降级至存量 Java AgentOrchestrator，零运维切换
> - 全栈落地：Java 17 / Spring Boot 4.0 + Python LangGraph FastAPI + Vue 3 管理后台 + 微信小程序
