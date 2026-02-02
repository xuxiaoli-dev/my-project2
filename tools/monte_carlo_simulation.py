import numpy as np
from langchain_core.tools import tool

from cache.simple_cache import CACHE, FEATURE_CN_NAME


@tool
def monte_carlo_simulation():
    """
    该方法使用蒙特卡罗模拟量化不确定性
    :return:
    """
    # 步骤5：蒙特卡洛模拟（量化不确定性）
    base_growth = CACHE['base_growth']
    target_pe_mid = CACHE['target_pe_mid']
    curr_eps = CACHE['curr_eps']
    delta_years = CACHE['delta_years']
    simulations = 1000
    # 模拟参数设置（结合轻资产风险特性）
    sim_growths = np.random.normal(base_growth, 0.05, simulations)  # 营收增长标准差5%
    sim_pes = np.random.normal(target_pe_mid, target_pe_mid * 0.1, simulations)  # PE标准差10%

    sim_prices = []
    for g, p in zip(sim_growths, sim_pes):
        g = min(max(g, -0.1), 0.4)  # 增长限制[-10%,40%]，避免研发失败/超预期增长极端值
        p = max(p, 5)  # PE下限5倍，轻资产企业合理估值底线
        f_eps = curr_eps * pow((1 + g), delta_years)  # 未来EPS=当前EPS*(1+增速)^时间
        sim_prices.append(f_eps * p)

    sim_prices = np.sort(sim_prices)
    valuation_mean = np.mean(sim_prices)
    ci_low = np.percentile(sim_prices, 5)
    ci_high = np.percentile(sim_prices, 95)
    CACHE["sim_prices"] = sim_prices
    CACHE["valuation_mean"] = valuation_mean
    CACHE["ci_low"] = ci_low
    CACHE["ci_high"] = ci_high

    tr_yoy = CACHE['tr_yoy']
    curr_price = CACHE['curr_price']

    resp_text = f"""蒙特卡洛模拟与置信区间计算结果：
    1. 模拟逻辑：基于1000次随机模拟，量化轻资产企业两大核心不确定性——
       - 成长不确定性：{FEATURE_CN_NAME['tr_yoy']}围绕{tr_yoy:.2f}%波动（标准差5%），反映研发转化效果的随机性；
       - 估值不确定性：{FEATURE_CN_NAME['pe_ttm']}围绕{target_pe_mid:.2f}倍波动（标准差10%），反映市场情绪对无形资产溢价的影响。
    2. 模拟结果：
       - 估值中枢（均值）：{valuation_mean:.2f}元，较当前价格{curr_price:.2f}元的预期空间为{(valuation_mean / curr_price - 1) * 100:+.2f}%；
       - 95%置信区间：下限{ci_low:.2f}元（悲观场景，如研发进度滞后），上限{ci_high:.2f}元（乐观场景，如技术突破）；
       - 风险控制：通过增长/{FEATURE_CN_NAME['pe_ttm']}限制，排除极端值（如{FEATURE_CN_NAME['pe_ttm']}<5倍、增速<-10%），确保结果符合轻资产行业规律。
    """

    CACHE["monte_carlo_simulation"] = resp_text

    return resp_text
