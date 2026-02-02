import os

import pandas as pd
from langchain_core.tools import tool

from cache.simple_cache import CACHE, FEATURE_CN_NAME
from dotenv import load_dotenv
import xgboost as xgb

load_dotenv(verbose=True)


@tool
def xgboost_predict():
    """
    调用XGBOOST模型进行预测（含特征重要性逻辑）
    :return: 预测结果表述
    """
    # 步骤4：XGBoost模型预测（含特征重要性逻辑）
    # 整合输入特征（安全填充）
    curr_pe = CACHE['curr_pe'] or 1.2
    pb = CACHE['pb'] or 1.2
    ps_ttm = CACHE['ps_ttm'] or 1.2
    total_mv = CACHE['total_mv'] or 1.2
    turnover_rate = CACHE['turnover_rate'] or 1.2
    roe = CACHE['roe'] or 1.2
    netprofit_yoy = CACHE['netprofit_yoy'] or 1.2
    rd_exp = CACHE['rd_exp'] or 1.2
    tr_yoy = CACHE['tr_yoy'] or 1.2

    input_data = pd.DataFrame({
        'pe_ttm': [curr_pe],
        'pb': [pb],
        'ps_ttm': [ps_ttm],
        'total_mv': [total_mv],
        'turnover_rate': [turnover_rate],
        'roe': [roe],
        'tr_yoy': [tr_yoy],
        'netprofit_yoy': [netprofit_yoy],
        'rd_exp': [rd_exp]
    })
    features_cols = CACHE['features_cols']

    X = input_data[features_cols].fillna(0)

    if X.shape[1] != len(features_cols):
        return None, f"特征维度不匹配，期望{len(features_cols)}个，实际{X.shape[1]}个，可能因Tushare接口字段更新"

    # XGBoost模型初始化
    model = xgb.XGBRegressor(objective='reg:squarederror')
    model._estimator_type = "regressor"
    # 模型加载逻辑
    MODEL_PATH = os.getenv("MODEL_WEIGHT_PATH")
    print(MODEL_PATH)
    if not os.path.exists(MODEL_PATH):
        print(f"警告：未找到模型文件 {MODEL_PATH}")
        model_available = False
    else:
        try:
            model.load_model(MODEL_PATH)
            model_available = True
        except Exception as e:
            print(f"模型加载失败: {e}")
            model_available = False

    target_pe_mid = model.predict(X)[0]
    CACHE["target_pe_mid"] = target_pe_mid
    # 获取特征重要性（异常处理）
    feature_importance = {}
    try:
        feature_importance = model.get_booster().get_score(importance_type='weight')
    except Exception as e:
        print(f"获取特征重要性失败: {e}")
        feature_importance = {feat: 0 for feat in features_cols[:3]}

    # 修改：特征重要性显示中文
    cn_features = CACHE['cn_features']
    top_3_feat = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
    top_feat_str = ", ".join([f"{FEATURE_CN_NAME[feat]}（重要性得分{score}）" for feat, score in top_3_feat])

    resp_text = f"""XGBoost模型预测合理PE（含特征重要性）结果：
    1. 模型输入特征：{', '.join(cn_features)}，共{len(features_cols)}个，覆盖估值（{FEATURE_CN_NAME['pe_ttm']}/{FEATURE_CN_NAME['pb']}/{FEATURE_CN_NAME['ps_ttm']}）、盈利（{FEATURE_CN_NAME['roe']}/{FEATURE_CN_NAME['netprofit_yoy']}）、成长（{FEATURE_CN_NAME['tr_yoy']}/{FEATURE_CN_NAME['rd_exp']}）、市场情绪（{FEATURE_CN_NAME['turnover_rate']}）四大维度，适配轻资产特性。
    2. 特征重要性分析：模型中影响最大的3个特征为{top_feat_str}——
       - 若{FEATURE_CN_NAME['pe_ttm']}重要性最高：说明当前估值锚点对合理PE影响最大，符合“以史为鉴”的估值逻辑；
       - 若{FEATURE_CN_NAME['rd_exp']}重要性高：说明研发投入是本次估值核心驱动，符合轻资产“技术护城河”逻辑。
    3. 预测结果：模型输出合理{FEATURE_CN_NAME['pe_ttm']}中枢为{target_pe_mid:.2f}倍——若该数值低于当前{FEATURE_CN_NAME['pe_ttm']}（{curr_pe:.2f}倍），说明当前估值可能高估，需结合成长潜力（{FEATURE_CN_NAME['tr_yoy']}{tr_yoy:.2f}%）重新评估。
    """

    CACHE["xgboost_predict"] = resp_text

    return resp_text
