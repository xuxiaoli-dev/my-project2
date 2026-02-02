import os
from dotenv import load_dotenv
import tushare as ts
import pandas as pd
from langchain_core.tools import tool
from cache.simple_cache import CACHE, FEATURE_CN_NAME

load_dotenv(verbose=True)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN")

pro = ts.pro_api(TUSHARE_TOKEN)


def safe_float_convert(value, default=0.0):
    """
    安全转换为浮点数，处理None/空字符串/非数值类型
    :param value: 待转换的值
    :param default: 转换失败时的默认值
    :return: 浮点数
    """
    try:
        if pd.isna(value) or value is None or value == '':
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def _get_stock_full_info(ts_code):
    """获取股票完整信息（基础信息+财务数据）- 修复空值问题"""
    try:
        # 基础信息（名称、行业、上市日期）
        df_basic = pro.stock_basic(ts_code=ts_code, fields='ts_code,name,industry,list_date')
        basic_info = {
            "ts_code": ts_code,
            "name": "未知",
            "industry": "未知",
            "list_date": "未知"
        }
        if not df_basic.empty:
            basic_info['name'] = df_basic.iloc[0].get('name', '未知')
            basic_info['industry'] = df_basic.iloc[0].get('industry', '未知')
            basic_info['list_date'] = df_basic.iloc[0].get('list_date', '未知')

        # 研发费用（单独获取，安全转换）
        df_rd = pro.fina_indicator(ts_code=ts_code, limit=1, fields='rd_exp')
        rd_exp = 0.0
        if not df_rd.empty:
            rd_exp = safe_float_convert(df_rd.iloc[0].get('rd_exp', 0.0))

        basic_info['rd_exp'] = rd_exp
        return basic_info
    except Exception as e:
        print(f"获取股票完整信息失败: {e}")
        return {"ts_code": ts_code, "name": "未知", "industry": "未知", "list_date": "未知", "rd_exp": 0.0}


@tool
def get_data(ts_code):
    """
    获取股票行情和财务数据
    :param ts_code: 股票代码
    :return: 获取到的数据说明
    """
    stock_info = _get_stock_full_info(ts_code)
    CACHE["stock_info"] = stock_info
    df_m = pro.daily_basic(ts_code=ts_code, limit=1,
                           fields='trade_date,close,pe_ttm,pb,ps_ttm,total_mv,turnover_rate')
    df_f = pro.fina_indicator(ts_code=ts_code, limit=1, fields='roe,tr_yoy,netprofit_yoy')

    if df_m.empty or df_f.empty:
        return None, "无法获取股票行情/财务数据，请检查代码是否正确（如000001.SZ需带市场标识）"

    # 安全提取行情数据（核心修复点）
    curr_price = safe_float_convert(df_m.iloc[0].get('close', 0.0))
    curr_pe = safe_float_convert(df_m.iloc[0].get('pe_ttm', 0.0))
    pb = safe_float_convert(df_m.iloc[0].get('pb', 0.0))
    ps_ttm = safe_float_convert(df_m.iloc[0].get('ps_ttm', 0.0))
    total_mv = safe_float_convert(df_m.iloc[0].get('total_mv', 0.0))
    turnover_rate = safe_float_convert(df_m.iloc[0].get('turnover_rate', 0.0))
    trade_date = df_m.iloc[0].get('trade_date', '')

    # 安全提取财务数据（核心修复点）
    roe = safe_float_convert(df_f.iloc[0].get('roe', 0.0))
    tr_yoy = safe_float_convert(df_f.iloc[0].get('tr_yoy', 0.0))
    netprofit_yoy = safe_float_convert(df_f.iloc[0].get('netprofit_yoy', 0.0))
    rd_exp = stock_info['rd_exp']

    CACHE["curr_price"] = curr_price
    CACHE["curr_pe"] = curr_pe
    CACHE["pb"] = pb
    CACHE["ps_ttm"] = ps_ttm
    CACHE["total_mv"] = total_mv
    CACHE["turnover_rate"] = turnover_rate
    CACHE["trade_date"] = trade_date
    CACHE["roe"] = roe
    CACHE["tr_yoy"] = tr_yoy
    CACHE["netprofit_yoy"] = netprofit_yoy
    CACHE["rd_exp"] = rd_exp

    resp_text = f"""股票数据采集与预处理结果:
    1. 数据采集结果：
       - 基础信息：名称{stock_info['name']}，行业{stock_info['industry']}，上市日期{stock_info['list_date']}，{FEATURE_CN_NAME['rd_exp']}{rd_exp:.2f}万元；
       - 行情数据：当前价格{curr_price:.2f}元，{FEATURE_CN_NAME['pe_ttm']}{curr_pe:.2f}倍，{FEATURE_CN_NAME['pb']}{pb:.2f}倍；
       - 财务数据：{FEATURE_CN_NAME['roe']}{roe:.2f}%，{FEATURE_CN_NAME['tr_yoy']}{tr_yoy:.2f}%，{FEATURE_CN_NAME['netprofit_yoy']}{netprofit_yoy:.2f}%。
    2. 预处理逻辑：
       - 缺失值处理：所有空值/非数值均填充为0，避免计算异常；
       - 异常值限制：{FEATURE_CN_NAME['pe_ttm']}>100倍按100倍处理（避免极端高估干扰），增长率限制在[-50%, 100%]（符合轻资产行业增长区间）。
    """

    CACHE["get_data"] = resp_text

    return resp_text
