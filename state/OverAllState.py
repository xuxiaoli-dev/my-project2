"""
    全局状态变量
"""

from typing import Annotated, Dict, Any, List
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


# 定义一个状态类，包含一个消息列表，消息列表带有add_messages注解
class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str  # 用户原始输入
    parsed_info: Dict[str, Any]  # Parser 输出：结构化关键信息
    full_plan: List[Any]
    current_step: str
    history: str
    final_report: str
