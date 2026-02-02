from datetime import datetime
from langchain_core.tools import tool
from cache.simple_cache import CACHE, FEATURE_CN_NAME


@tool
def basic_calculate():
    """
    该方法用于基础参数计算与特征逻辑融合
    :return: 基础参数计算与特征逻辑融合结果表述
    """
    trade_date = CACHE["trade_date"]
    target_date = CACHE["target_date"]
    if not trade_date:
        return None, "无法获取交易日期，数据异常"

    now_date = datetime.strptime(trade_date, '%Y%m%d')
    target_date = datetime.strptime(target_date, '%Y%m%d')
    delta_years = (target_date - now_date).days / 365.25  # 时间跨度（年）
    CACHE["delta_years"] = delta_years

    # 核心指标计算（增加除0保护）
    curr_price = CACHE["curr_price"]
    curr_pe = CACHE["curr_pe"]
    tr_yoy = CACHE["tr_yoy"]
    roe = CACHE["roe"]
    rd_exp = CACHE["rd_exp"]
    pb = CACHE["pb"]

    curr_eps = curr_price / curr_pe if (curr_pe != 0 and curr_pe != 0.0) else 0.0
    base_growth = tr_yoy / 100  # 标准化增长率

    CACHE["curr_eps"] = curr_eps
    CACHE["base_growth"] = base_growth

    resp_text = f"""基础参数计算与特征逻辑融合结果：
    1. 时间维度计算：当前数据日期{now_date.strftime('%Y-%m-%d')}，目标日期{target_date.strftime('%Y-%m-%d')}，时间跨度{delta_years:.4f}年——跨度越长，需越高研发投入支撑增长（当前{FEATURE_CN_NAME['rd_exp']}{rd_exp:.2f}万元，需结合行业判断是否充足）。
    2. 盈利指标计算：
       - 每股收益（EPS）= 当前价格/{FEATURE_CN_NAME['pe_ttm']} = {curr_price:.2f}/{curr_pe:.2f} = {curr_eps:.4f}元/股——轻资产企业EPS增长依赖营收扩张（当前{FEATURE_CN_NAME['tr_yoy']}{tr_yoy:.2f}%），而非资产投入。
       - {FEATURE_CN_NAME['roe']}{roe:.2f}%的解读：轻资产企业{FEATURE_CN_NAME['roe']}>15%通常为优秀水平，若高于行业均值，说明盈利效率具备优势，可支撑更高估值中枢。
    3. 估值锚点验证：当前{FEATURE_CN_NAME['pb']}{pb:.2f}倍——若行业平均{FEATURE_CN_NAME['pb']}为X倍，当前{FEATURE_CN_NAME['pb']}若高于均值，需通过高{FEATURE_CN_NAME['roe']}（{roe:.2f}%）或高{FEATURE_CN_NAME['rd_exp']}（{rd_exp:.2f}万元）验证合理性，避免无形资产溢价过度。
    """

    CACHE["basic_calculate"] = resp_text

    return resp_text
