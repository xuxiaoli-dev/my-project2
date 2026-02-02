"""
    核心工作流
"""
import ast
import time
from datetime import datetime

from typing import Literal
from langgraph.constants import END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import JsonOutputParser
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import MemorySaver

from llm.llm import bound_llm, llm
from state.OverAllState import State
from langchain_core.prompts import ChatPromptTemplate
from prompt.parser_prompt import PARSER_PROMPT_TEMPLATE
from prompt.plan_prompt import PLANNER_PROMPT_TEMPLATE
from prompt.execute_prompt import EXECUTOR_PROMPT_TEMPLATE
from prompt.report_prompt import REPORT_TEMPLATE_TEMPLATE
from tools.tools_sign_up import tools
from cache.simple_cache import CACHE, FEATURE_CN_NAME, FEATURE_MEANING


class GraphNodes:
    """
    工作流节点处理器
    包含所有可用的文本处理节点，每个节点负责特定的处理任务
    """

    def __init__(self):
        """初始化工作流节点，创建Qwen模型实例"""
        self.llm = llm
        self.bound_llm = bound_llm
        self.tool_node = ToolNode(tools)

    def print_char_by_char(self, text, delay=0.01):
        """
        逐字打印文本，模拟打字效果（修复无限递归和参数错误）
        :param text: 要打印的文本
        :param delay: 每个字符的延迟时间（秒）
        """
        # 遍历文本中的每个字符，逐字打印
        for char in text:
            # 使用 Python 内置 print 函数，指定 end='' 不换行，flush=True 强制刷新缓冲区
            print(char, end='', flush=True)
            time.sleep(delay)
        # 打印完成后换行，保持格式整洁
        print()

    def parser_input_node(self, state: State) -> dict:
        # 设置默认目标时间段
        default_target_time = datetime.now().strftime("%Y%m%d")
        # 设置用户输入
        user_input = state["messages"][-1].content
        # 设置对话模板
        prompt_template = ChatPromptTemplate.from_messages(
            [("system", PARSER_PROMPT_TEMPLATE), ("user", "用户输入：{user_input}")])
        chain = prompt_template | self.llm | JsonOutputParser()
        response_dict = chain.invoke({
            "default_target_time": default_target_time,
            "user_input": user_input
        })

        return {
            "messages": AIMessage(content=f"✅ 解析用户输入完成"),
            "parsed_info": response_dict,
            "user_input": user_input,
        }

    def planner_node(self, state: State) -> dict:
        user_input = state["user_input"]
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=user_input)
        # 为了生成计划，我们构建一个简单的消息列表
        messages = [{"role": "user", "content": prompt}]
        response_text = self.llm.invoke(messages).content
        self.print_char_by_char(f"✅ 计划已生成:\n{response_text}")
        # 解析LLM输出的列表字符串
        try:
            # 找到```python和```之间的内容
            plan_str = response_text.split("```python")[1].split("```")[0].strip()
            # 使用ast.literal_eval来安全地执行字符串，将其转换为Python列表
            plan = ast.literal_eval(plan_str)
            return {
                "messages": AIMessage(content=f"✅ 已经生成完整执行计划"),
                "full_plan": plan
            }
        except (ValueError, SyntaxError, IndexError) as e:
            self.print_char_by_char(f"❌ 解析计划时出错: {e}")
            self.print_char_by_char(f"原始响应: {response_text}")
            return {}
        except Exception as e:
            self.print_char_by_char(f"❌ 解析计划时发生未知错误: {e}")
            return {}

    def exe_node(self, state: State) -> dict:
        user_input = state["user_input"]
        plan = state["full_plan"]
        self.print_char_by_char("\n--- 正在执行计划 ---")
        history = ""  # 用于存储历史步骤和结果的字符串
        for i, step in enumerate(plan):
            self.print_char_by_char(f"\n-> 正在执行步骤 {i + 1}/{len(plan)}: {step}")

            prompt = EXECUTOR_PROMPT_TEMPLATE.format(
                question=user_input,
                plan=plan,
                history=history if history else "无",  # 如果是第一步，则历史为空
                current_step=step
            )

            messages = [{"role": "user", "content": prompt}]

            llm_response = self.bound_llm.invoke(messages) or ""
            resp_text = None
            if hasattr(llm_response, "tool_calls") and llm_response.tool_calls:
                self.print_char_by_char(f"🔧 检测到工具调用，正在执行：{llm_response.tool_calls}")
                # ① 封装工具调用消息（符合LangGraph ToolNode要求）
                tool_call_message = AIMessage(
                    content=llm_response.content or "",
                    tool_calls=llm_response.tool_calls,
                    response_metadata=llm_response.response_metadata
                )
                # ② 使用ToolNode执行工具（核心：执行工具并获取结果）
                # ToolNode需要接收包含tool_calls的消息列表
                tool_input_state = {"messages": [tool_call_message]}
                tool_output_state = self.tool_node.invoke(tool_input_state)

                # ③ 提取工具执行结果
                tool_result_message = tool_output_state["messages"][-1]
                resp_text = tool_result_message
                self.print_char_by_char(f"✅ 工具执行完成，结果：{tool_result_message.content[:200]}...")  # 截断打印

            # 更新历史记录，为下一步做准备
            history += f"步骤 {i + 1}: {step}\n结果: {resp_text}\n\n"

            self.print_char_by_char(f"✅ 步骤 {i + 1} 已完成，结果: {resp_text}")

        return {}

    def generate_valuation_report(self, valuation_data, reasoning_steps, stock_basic_info=None):
        """
        基于模板生成纯段落格式估值报告，融入特征金融意义与市场对标分析
        :param valuation_data: 估值数据字典
        :param reasoning_steps: 推理步骤文本
        :param stock_basic_info: 股票基础信息（名称、行业等）
        :return: 报告内容 / 错误信息
        """

        # 补充股票基础信息（若未获取到则留空）
        stock_name = stock_basic_info.get('name', '未知') if stock_basic_info else '未知'
        industry = stock_basic_info.get('industry', '未知') if stock_basic_info else '未知'
        establish_date = stock_basic_info.get('list_date', '未知') if stock_basic_info else '未知'

        # 计算预期空间
        upside = (valuation_data['valuation_mean'] / valuation_data['current_price'] - 1) * 100

        # 特征含义汇总（修改：使用中文特征名）
        feature_summary = "\n".join(
            [f"- {FEATURE_CN_NAME[feat]}：{FEATURE_MEANING[feat]}" for feat in valuation_data['features_cols']])

        prompt = REPORT_TEMPLATE_TEMPLATE.format(
            reasoning_steps=reasoning_steps,
            stock_code=valuation_data['code'], stock_name=stock_name, industry=industry, establish_date=establish_date,
            current_price=valuation_data['current_price'], pb_explain=FEATURE_CN_NAME['pb'], pb=valuation_data["pb"],
            roe_explain=FEATURE_CN_NAME['roe'], roe=valuation_data['roe'],
            growth=valuation_data['growth'], rd_exp_explain=FEATURE_CN_NAME['rd_exp'], rd_exp=valuation_data['rd_exp'],
            target_date=valuation_data['target_date'], pe_ttm_explain=FEATURE_CN_NAME['pe_ttm'],
            target_pe=valuation_data['target_pe'],
            valuation_mean=valuation_data['valuation_mean'], ci_low=valuation_data['ci_low'],
            ci_high=valuation_data['ci_high'],
            upside=upside, features_cols=valuation_data['features_cols'],
            ps_ttm_explain=FEATURE_CN_NAME['ps_ttm'], feature_summary=feature_summary,
            turnover_rate_explain=FEATURE_CN_NAME['turnover_rate'],
        )

        messages = [{"role": "user", "content": prompt}]

        print(messages)

        llm_response = self.llm.invoke(messages) or ""

        return llm_response.content

    def report_gen_node(self, state: State) -> dict:
        """完整流程：估值推理→大模型报告生成→逐字输出"""
        # 2. 整理股票基础信息
        stock_info = CACHE["stock_info"]
        name = stock_info["name"]
        industry = stock_info["industry"]
        list_date = stock_info["list_date"]
        rd_exp = CACHE["rd_exp"]
        stock_basic_info = {
            'name': name, 'industry': industry,
            'list_date': list_date, 'rd_exp': rd_exp
        }

        valuation_data = CACHE["val_dict"]

        # 3. 生成并输出报告
        self.print_char_by_char("\n\n=== 正在生成轻资产企业估值报告（纯段落版） ===", delay=0.02)
        introduce_text = CACHE["introduce"]
        get_data_text = CACHE["get_data"]
        xgboost_predict_text = CACHE["xgboost_predict"]
        basic_calculate_text = CACHE["basic_calculate"]
        monte_carlo_simulation_text = CACHE["monte_carlo_simulation"]
        val_conclusion_gen_text = CACHE["val_conclusion_gen"]

        reasoning_steps = "".join(
            [introduce_text, get_data_text, xgboost_predict_text, basic_calculate_text, monte_carlo_simulation_text,
             val_conclusion_gen_text])
        report_content = self.generate_valuation_report(
            valuation_data, reasoning_steps, stock_basic_info
        )

        # 4. 逐字输出报告（带标题）
        self.print_char_by_char("\n\n" + "=" * 80, delay=0.005)
        report_title = f"{valuation_data['name']}（{valuation_data['code']}）轻资产企业估值报告"
        self.print_char_by_char(report_title, delay=0.05)
        self.print_char_by_char(f"报告日期：{datetime.now().strftime('%Y年%m月%d日')}", delay=0.05)
        self.print_char_by_char("=" * 80 + "\n", delay=0.005)
        self.print_char_by_char(report_content, delay=0.008)

        return {
            "final_report": report_content
        }

    def should_continue(self, state: State) -> Literal["executor_node", "__end__"]:
        """
        决定是就行执行计划还是结束
        :param state:
        :return:
        """
        current_step = state["current_step"]
        if current_step == "end":
            return "__end__"
        return "executor_node"


if __name__ == '__main__':
    # 初始化工作流节点处理器
    wf_nodes = GraphNodes()
    # 构建图
    workflow = StateGraph(State)
    # 添加自定义节点（解析输入）
    workflow.add_node("parser_input_node", wf_nodes.parser_input_node)
    workflow.add_node("planner_node", wf_nodes.planner_node)
    workflow.add_node("exe_node", wf_nodes.exe_node)
    workflow.add_node("report_gen_node", wf_nodes.report_gen_node)

    # 编排工作流（示例：解析输入 → 工具执行）
    workflow.add_edge(START, "parser_input_node")
    workflow.add_edge("parser_input_node", "planner_node")
    workflow.add_edge("planner_node", "exe_node")
    workflow.add_edge("exe_node", "report_gen_node")
    workflow.add_edge("report_gen_node", END)

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    # 会话隔离机制，A用户打开是A用户的会话，使用线程ID作区分
    config = {"configurable": {"thread_id": "2"}}

    # 模拟和大模型的交互流程
    input_message = HumanMessage(content="同花顺(300033.SZ)进行估值,估值时间20250310")
    app.invoke({"messages": [input_message]}, config=config)  # 两个修改：1. 传入 config 2. 输入需包装为符合 State 结构的字典