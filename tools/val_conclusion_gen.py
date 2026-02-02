from langchain_core.tools import tool

from cache.simple_cache import CACHE, FEATURE_CN_NAME


@tool
def val_conclusion_gen():
    """
    该方法用于生成最终估值结论（含市场对标提示）
    :return: 返回最终估值结论表述
    """
    # 步骤6：最终估值结论（含市场对标提示）
    valuation_mean = CACHE["valuation_mean"]
    curr_price = CACHE["curr_price"]
    ci_low = CACHE["ci_low"]
    ci_high = CACHE["ci_high"]
    rd_exp = CACHE["rd_exp"]
    tr_yoy = CACHE["tr_yoy"]
    target_pe_mid = CACHE["target_pe_mid"]
    upside = (valuation_mean / curr_price - 1) * 100 if curr_price != 0 else 0.0
    if curr_price < ci_low:
        conclusion = f"显著低估——当前价格低于95%置信区间下限，安全边际高，可能因市场低估研发价值（当前{FEATURE_CN_NAME['rd_exp']}{rd_exp:.2f}万元）"
    elif curr_price > ci_high:
        conclusion = f"显著高估——当前价格高于95%置信区间上限，需警惕情绪退潮风险，若{FEATURE_CN_NAME['tr_yoy']}（{tr_yoy:.2f}%）不及预期，估值可能下修"
    else:
        conclusion = f"估值合理——价格处于正常波动区间，需跟踪研发投入转化效果（如后续{FEATURE_CN_NAME['tr_yoy']}是否维持{tr_yoy:.2f}%以上）"
    stock_info = CACHE["stock_info"]
    ts_code = stock_info["ts_code"]

    val_dict = {
        'code': ts_code, 'name': stock_info['name'], 'industry': stock_info['industry'],
        'list_date': stock_info['list_date'], 'rd_exp': rd_exp,
        'current_price': curr_price, 'pb': CACHE['pb'], 'roe': CACHE['roe'],
        'growth': tr_yoy, 'target_pe': target_pe_mid,
        'valuation_mean': valuation_mean, 'ci_low': ci_low, 'ci_high': ci_high,
        'target_date': CACHE["target_date"], 'features_cols': CACHE["features_cols"],
    }
    CACHE["val_dict"] = val_dict

    resp_text = f"""最终估值结论与市场对标建议：
    1. 核心结论：{conclusion}
    2. 预期空间：{upside:+.2f}%——若为正，建议结合行业平均预期空间（如轻资产成长赛道平均预期空间15%）判断是否具备吸引力；
    3. 市场对标要点：
       - 横向对比：需与同行业公司比{FEATURE_CN_NAME['pe_ttm']}/{FEATURE_CN_NAME['pb']}（如行业平均{FEATURE_CN_NAME['pe_ttm']}25.00倍，当前预测{FEATURE_CN_NAME['pe_ttm']}{target_pe_mid:.2f}倍是否合理）；
       - 纵向对比：需与公司历史估值分位（如近3年{FEATURE_CN_NAME['pe_ttm']}分位是否低于50%）结合，避免单一维度误判；
       - 轻资产特殊对标：需对比{FEATURE_CN_NAME['rd_exp']}占比（当前{FEATURE_CN_NAME['rd_exp']}{rd_exp:.2f}万元，占营收比重X%）与行业龙头，判断技术壁垒是否足够。
    """

    CACHE["val_conclusion_gen"] = resp_text

    return resp_text
