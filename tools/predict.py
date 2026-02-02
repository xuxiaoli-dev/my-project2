"""
    调用模型进行估值
"""

import tushare as ts
import pandas as pd
import numpy as np
import xgboost as xgb
import os
from datetime import datetime

from langchain_core.tools import tool

# ==========================================
# 1. 基础配置
# ==========================================
TOKEN = '3fbb59dadf1983afc004757a9c5bfab411be5eda0e8eadae10d888ca'
ts.set_token(TOKEN)
pro = ts.pro_api()
MODEL_PATH = "../model/opt_pe_model.json"


class AdvancedFutureValuationAgent:
    def __init__(self):
        self.model = xgb.XGBRegressor()
        if not os.path.exists(MODEL_PATH):
            print(f"警告：未找到模型文件 {MODEL_PATH}")
            exit()
        self.model.load_model(MODEL_PATH)
        self.features_cols = ['pe_ttm', 'pb', 'ps_ttm', 'total_mv', 'turnover_rate', 'roe', 'tr_yoy', 'netprofit_yoy',
                              'rd_exp']

    def predict_with_confidence(self, ts_code, target_date_str):
        try:
            # A. 获取行情与财务指标
            df_m = pro.daily_basic(ts_code=ts_code, limit=1,
                                   fields='trade_date,close,pe_ttm,pb,ps_ttm,total_mv,turnover_rate')
            df_f = pro.fina_indicator(ts_code=ts_code, limit=1, fields='roe,tr_yoy,netprofit_yoy,rd_exp')

            if df_m.empty or df_f.empty:
                return None, "无法获取该股票数据"

            # B. 基础参数计算
            now_date = datetime.strptime(df_m['trade_date'].iloc[0], '%Y%m%d')
            target_date = datetime.strptime(target_date_str, '%Y%m%d')
            delta_years = (target_date - now_date).days / 365.25

            curr_price = float(df_m['close'].iloc[0])
            curr_pe = float(df_m['pe_ttm'].iloc[0])
            curr_eps = curr_price / curr_pe if curr_pe != 0 else 0
            base_growth = float(df_f['tr_yoy'].iloc[0]) / 100

            # C. 模型预测合理 PE (中枢)
            input_data = pd.concat([df_m.reset_index(drop=True), df_f.reset_index(drop=True)], axis=1)
            X = input_data[self.features_cols].apply(pd.to_numeric).fillna(0)
            target_pe_mid = self.model.predict(X)[0]

            # D. 蒙特卡洛模拟 (1000次) 以生成置信区间
            # 假设增长率标准差为 5%，PE 预测标准差为 10%
            simulations = 1000
            sim_growths = np.random.normal(base_growth, 0.05, simulations)
            sim_pes = np.random.normal(target_pe_mid, target_pe_mid * 0.1, simulations)

            sim_prices = []
            for g, p in zip(sim_growths, sim_pes):
                g = min(max(g, -0.1), 0.4)  # 限制异常增速
                p = max(p, 5)  # 限制异常低估
                f_eps = curr_eps * pow((1 + g), delta_years)
                sim_prices.append(f_eps * p)

            sim_prices = np.sort(sim_prices)

            return {
                'code': ts_code,
                'current_price': curr_price,
                'pb': float(df_m['pb'].iloc[0]),
                'roe': float(df_f['roe'].iloc[0]),
                'target_pe': target_pe_mid,
                'growth': base_growth * 100,
                'valuation_mean': np.mean(sim_prices),
                'ci_low': np.percentile(sim_prices, 5),  # 5%分位数（悲观）
                'ci_high': np.percentile(sim_prices, 95),  # 95%分位数（乐观）
                'target_date': target_date_str
            }, None

        except Exception as e:
            return None, str(e)


# ==========================================
# 3. 调用模型封装为工具函数
# ==========================================
# @tool
def predict(stock_code: str, end_time: str) -> str:
    """
    根据股票代码和目标日期调用模型进行估值预测
    :param stock_code: 股票代码
    :param end_time: 目标日期
    :return: 根据计算结果生成的指标和结论
    """
    agent = AdvancedFutureValuationAgent()
    res, err = agent.predict_with_confidence(stock_code, end_time)
    upside = (res['valuation_mean'] / res['current_price'] - 1) * 100
    base_params = f"【标的基础参数】\n"
    current_price = f"  当前价格: {res['current_price']:.2f} | PB(市净率): {res['pb']:.2f}\n"
    roe = f"  ROE(净资产收益率): {res['roe']:.2f}% | 营收增长参考: {res['growth']:.2f}%\n"
    target_date = f"\n【模型估值分析 (目标日期: {res['target_date']})】\n"
    pe = f"  模型预测合理 PE : {res['target_pe']:.2f} 倍\n"
    pre_val_center = f"  预测估值中枢 : {res['valuation_mean']:.2f} 元\n"
    confidence_interval_95_percent = f"  95% 置信区间 : [{res['ci_low']:.2f} - {res['ci_high']:.2f}]\n"
    risk_val = f"\n【风险评估结论】\n"
    pre_space = f"  预期空间: {upside:+.2f}%\n"
    if res['current_price'] < res['ci_low']:
        diagnostic_conclusion = "  诊断结论: [显著低估] 股价低于 95% 置信区间下限，具备高安全边际。\n"
    elif res['current_price'] > res['ci_high']:
        diagnostic_conclusion = "  诊断结论: [显著高估] 股价已透支乐观预期，建议警惕风险。\n"
    else:
        diagnostic_conclusion = "  诊断结论: [估值合理] 价格处于统计波动的正常区间内。\n"
    conclusion = "".join(
        [base_params, current_price, roe, target_date, pe, pre_val_center, confidence_interval_95_percent, risk_val,
         pre_space,
         diagnostic_conclusion])
    return conclusion

if __name__ == '__main__':
    predict(stock_code='002300.SZ', end_time='20260630')