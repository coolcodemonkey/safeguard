"""
SafeGuard Agent Service - 状态定义
LangGraph StateGraph 的状态类型，携带整个 Agent 执行过程的上下文
"""
from typing import TypedDict, Annotated, Optional, List, Dict, Any
from operator import add


class AgentState(TypedDict):
    """
    LangGraph 全局状态。

    字段说明：
      - messages:      对话历史（LangGraph 标准格式），Operator "add" 使节点间增量追加
      - plan:          Planning 阶段 LLM 生成的执行计划，每项包含 step/task/tool
      - step_idx:      当前执行到计划的第几步，-1 表示尚未开始
      - tool_results:  已执行工具的结果列表，用于 Reflection 阶段检查
      - reflection_notes: Reflection 阶段 LLM 对执行结果的评价和修正建议
      - retry_count:   当前步骤的重试次数，超过阈值触发降级
      - final_report:  最终生成的综合报告文本
      - session_id:    会话 ID，用于记忆系统
      - mode:          请求模式：ANALYSIS / SIMULATION / MULTI_MODAL
      - file_path:     上传文件路径（多模态检测用）
      - file_type:     文件类型：audio / video
    """
    messages: Annotated[List[Dict[str, Any]], add]
    plan: List[Dict[str, str]]
    step_idx: int
    tool_results: Annotated[List[Dict[str, Any]], add]
    reflection_notes: str
    retry_count: int
    final_report: str
    session_id: str
    mode: str
    file_path: Optional[str]
    file_type: Optional[str]
