"""
    创建llm
"""
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
import os
from dotenv import load_dotenv
from tools.tools_sign_up import tools

load_dotenv(verbose=True)

model = os.getenv("MODEL")
api_key = os.getenv("DEEPSEEK_API_KEY")
temperature = os.getenv("TEMPERATURE")
llm = ChatDeepSeek(
    model=model,
    api_key=api_key,
    temperature=temperature
)

bound_llm = llm.bind_tools(tools)


@tool
def add(a: int, b: int) -> int:
    """
    计算a+b的结果
    :param a: 第一个数字
    :param b: 第二个数字
    :return: a+b的结果
    """
    return a + b


llm_with_tools = llm.bind_tools([add])

msg = AIMessage(content='', tool_calls=[
    {'name': 'add', 'args': {'a': 3, 'b': 4}, 'id': 'call_00_9Og3adfcnT10r76eQYvWbCqs', 'type': 'tool_call'}])
