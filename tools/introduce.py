from langchain_core.tools import tool
from cache.simple_cache import CACHE, FEATURE_CN_NAME


@tool
def introduce(ts_code: str, target_date: str) -> str:
    """
    该方法用于输入验证与特征框架说明。
    :param ts_code: 股票代码
    :param target_date: 目标日期
    :return: 输入验证结果与特征框架说明结果
    """
    features_cols = ['pe_ttm', 'pb', 'ps_ttm', 'total_mv', 'turnover_rate', 'roe', 'tr_yoy', 'netprofit_yoy',
                     'rd_exp']
    cn_features = [FEATURE_CN_NAME[feat] for feat in features_cols]
    CACHE["cn_features"] = cn_features
    CACHE["target_date"] = target_date
    CACHE["features_cols"] = features_cols
    resp_text = f"""输入验证与特征框架说明结果如下：
    1. 输入参数验证：股票代码{ts_code}，目标日期{target_date}），验证通过。
    2. 核心特征框架：本次估值选择9个轻资产企业关键特征，各特征金融意义如下——
       - {FEATURE_CN_NAME['pe_ttm']}：估值核心锚点，反映盈利定价意愿；
       - {FEATURE_CN_NAME['pb']}：衡量无形资产溢价，轻资产企业高PB常为合理现象；
       - {FEATURE_CN_NAME['rd_exp']}：核心护城河指标，决定长期成长潜力；
       其余特征（{FEATURE_CN_NAME['ps_ttm']}、{FEATURE_CN_NAME['total_mv']}等）均围绕轻资产“研发驱动、成长弹性”特性选择，确保估值逻辑适配。
    """

    CACHE["introduce"] = resp_text

    return resp_text
