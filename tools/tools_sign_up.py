"""
    将工具进行注册,提供工具列表以供工具调用节点使用
"""

from tools.introduce import introduce
from tools.get_data import get_data
from tools.basic_calculate import basic_calculate
from tools.xgboost_predict import xgboost_predict
from tools.monte_carlo_simulation import monte_carlo_simulation
from tools.val_conclusion_gen import val_conclusion_gen

# 将工具函数存入列表中
tools = [introduce, get_data, basic_calculate, xgboost_predict, monte_carlo_simulation, val_conclusion_gen]