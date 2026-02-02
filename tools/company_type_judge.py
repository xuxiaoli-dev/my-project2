"""
    判断企业类型工具函数
"""
# -*- coding: utf-8 -*-
from langchain_core.tools import tool

import datetime
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')


# ====================== 0.工具函数 ======================
def get_near_year(input_date_str):
    """
    根据输入日期找到最近的年份
    :param input_date_str:
    :return:
    """
    input_date = datetime.datetime.strptime(input_date_str, "%Y%m%d")
    year = input_date.year
    report_year = year - 1
    report_date_str = f"{report_year}1231"
    return report_date_str


# ====================== 1. 核心规则配置（可直接调整） ======================
# 阈值配置
THRESHOLDS = {
    'high_growth': 0.20,  # 高增长阈值（CAGR > 20%）
    'stable_growth': -0.05,  # 稳定/低增长阈值（-5% ≤ CAGR ≤ 20%）
    'heavy_asset': 0.40,  # 重资产阈值（固定资产占比 > 40%）
    'startup_years': 5,  # 初创期年限（成立≤5年）
    'recession_loss_years': 2,  # 衰退期：近3年亏损≥2年
    'recession_neg_growth_years': 2  # 衰退期：近3年营收负增长≥2年
}

# 强周期行业清单（模糊匹配）
STRONG_CYCLE_INDUSTRIES = {
    # 金融类
    '银行', '证券', '保险', '多元金融', '非银金融',
    # 房地产及产业链
    '房地产开发', '园区开发', '全国地产', '区域地产', '建筑工程',
    '工程机械', '建材', '水泥', '玻璃', '其他建材', '装修装饰',
    '家具行业', '家用电器', '房产服务',
    # 工业原材料
    '钢铁', '普钢', '特种钢', '钢加工', '有色金属', '铜', '铝',
    '铅锌', '黄金', '小金属', '煤炭开采', '煤炭采选', '焦炭加工',
    '石油化工', '石油贸易', '油气开采',
    # 基础化工
    '化工原料', '基础化工', '氯碱', '化肥', '农药', '染料涂料',
    '化纤', '塑料', '橡胶', '化工机械',
    # 交通运输
    '航空运输', '航运', '水运', '港口', '铁路运输', '公路', '路桥'
}

TYPE_RESULT_FILE_PATH = "../data/企业类型判定结果_2024.csv"
FIN_DATA_FILE_PATH = "../data/目标表_修正列名后.csv"


# ====================== 2. 数据读取与预处理 ======================
def load_and_preprocess_data(file_path, end_time):
    """
    读取数据，筛选年报数据，处理缺失值
    """
    # 构建过滤条件
    end_time_date = datetime.datetime.strptime(end_time, "%Y%m%d")
    year = end_time_date.year
    base_year = str(year)

    # 读取全量数据
    df = pd.read_csv(file_path)

    # 筛选所有12月31日的年报数据（所有年份）
    df['end_date_str'] = df['end_date'].astype(str)
    df_year_end = df[df['end_date_str'].str.endswith('1231')].copy()

    # 筛选基准年数据（用于匹配最新企业信息）
    df_base = df_year_end[df_year_end['end_date_str'].str[:4] == base_year].copy()

    # 处理缺失值（仅保留核心字段完整的样本）
    core_cols = ['ts_code', 'stock_name', 'end_date', 'total_revenue', 'n_income_attr_p', 'industry']
    df_base_clean = df_base.dropna(subset=core_cols).copy()

    # 固定资产占比缺失：行业均值填充
    df_base_clean['fix_assets_ratio'] = df_base_clean.groupby('industry')['fix_assets_ratio'].transform(
        lambda x: x.fillna(x.mean())
    )
    # 成立年限缺失：中位数填充
    df_base_clean['stock_age_years'] = df_base_clean['stock_age_years'].fillna(
        df_base_clean['stock_age_years'].median())

    # 最终缺失检查
    final_missing = df_base_clean[core_cols + ['fix_assets_ratio', 'stock_age_years']].isnull().sum()

    return df_base_clean, df_year_end


# ====================== 3. 计算核心判定指标 ======================
def calculate_judge_indicators(df_base_clean, df_year_end, ts_code, end_time):
    print("当前使用的数据日期:", end_time)
    # 获取该企业所有年报数据
    df_company = df_year_end[df_year_end['ts_code'] == ts_code].copy()
    if len(df_company) == 0:
        return

    # 构建目标年份近四期的年份
    end_time_date = datetime.datetime.strptime(end_time, "%Y%m%d")
    end_year = end_time_date.year
    start_year = end_year - 3
    target_years = [str(year) for year in range(start_year, end_year + 1)]

    # 筛选目标年份数据
    df_company['year'] = df_company['end_date_str'].str[:4]
    df_company_target = df_company[df_company['year'].isin(target_years)].copy()

    # 仅保留4期完整数据的企业
    if len(df_company_target) != 4:
        return

        # 按年份排序
    df_company_target = df_company_target.sort_values('year', ascending=True)
    revenue = df_company_target['total_revenue'].values  # 2021,2022,2023,2024营收
    profit = df_company_target['n_income_attr_p'].values  # 2021,2022,2023,2024归母净利润

    # 数据有效性检查
    if np.isnan(revenue).any() or np.isnan(profit).any() or (revenue <= 0).any():
        return

    # 1. 计算CAGR（3年复合增长率）
    cagr = (revenue[-1] / revenue[0]) ** (1 / 3) - 1

    # 2. 近3年亏损年份数
    profit_3y = profit[1:]  # 跳过开始年
    loss_years = sum(1 for p in profit_3y if p < 0)

    # 3. 近3年营收负增长年份数
    revenue_growth = [(revenue[i] - revenue[i - 1]) / revenue[i - 1] for i in range(1, 4)]
    neg_growth_years = sum(1 for g in revenue_growth if g < 0)

    # 获取2024年最新企业信息
    base_info = df_base_clean[df_base_clean['ts_code'] == ts_code].iloc[0]

    judge_data = []

    judge_data.append({
        # 基础信息
        '股票代码': ts_code,
        '股票名称': base_info['stock_name'],
        '报告期': base_info['end_date'],
        '所属行业': base_info['industry'],
        '成立年限（年）': round(base_info['stock_age_years'], 2),
        '固定资产占比': round(base_info['fix_assets_ratio'], 4),
        # 2024年最新财务数据
        '最新年份营收（元）': base_info['total_revenue'],
        '最新年份归母净利润（元）': base_info['n_income_attr_p'],
        # 核心判定指标
        '近三年营收CAGR': round(cagr, 4),
        '近三年亏损年份数': loss_years,
        '近三年营收负增长年份数': neg_growth_years
    })

    df_judge = pd.DataFrame(judge_data)
    return df_judge


# ====================== 4. 核心判定规则落地 ======================
def judge_enterprise_type(row):
    """
    严格按规则判定企业类型：
    步骤1：判定周期属性 → 步骤2：判定衰退期 → 步骤3：判定增长类型 → 步骤4：判定资产结构 → 步骤5：判定生命周期
    """
    # 步骤1：周期性行业判定
    industry = str(row['所属行业']).lower()
    for cycle_ind in STRONG_CYCLE_INDUSTRIES:
        if cycle_ind in industry:
            return "周期性行业企业"

    # 步骤2：衰退期判定（近3年≥2年亏损 + ≥2年营收负增长）
    if (row['近三年营收负增长年份数'] >= THRESHOLDS['recession_neg_growth_years'] and
            row['近三年亏损年份数'] >= THRESHOLDS['recession_loss_years']):
        return "衰退期企业"

    # 步骤3：增长类型判定
    cagr = row['近三年营收CAGR']
    # 资产结构判定
    is_heavy = 1 if row['固定资产占比'] > THRESHOLDS['heavy_asset'] else 0
    # 生命周期判定
    is_startup = 1 if row['成立年限（年）'] <= THRESHOLDS['startup_years'] else 0

    # 高增长企业（CAGR > 20%）
    if cagr > THRESHOLDS['high_growth']:
        # 盈利状态：近3年亏损≤1年视为盈利
        if row['近三年亏损年份数'] <= 1:
            return "成长期盈利重资产" if is_heavy else "成长期盈利轻资产"
        # 未盈利状态
        else:
            if is_startup:
                return "初创期末盈利重资产" if is_heavy else "初创期末盈利轻资产"
            else:
                return "成长期未盈利重资产" if is_heavy else "成长期未盈利轻资产"

    # 稳定/低增长企业（-5% ≤ CAGR ≤ 20%）
    elif THRESHOLDS['stable_growth'] <= cagr <= THRESHOLDS['high_growth']:
        if row['近三年亏损年份数'] <= 1:
            return "成熟期盈利稳定重资产" if is_heavy else "成熟期盈利稳定轻资产"
        else:
            return "非周期非增长亏损（需复核）"

    # 异常增长企业（CAGR < -5%，未触发衰退期）
    else:
        return "异常增长企业（需复核）"


@tool
def company_type_judge(end_time: str, stock_code: str) -> str:
    """
    该工具会根据接受的目标日期和股票代码判断企业类型
    :param end_time: 目标日期
    :param stock_code:  股票代码
    :return: 企业类型
    """
    # 1.计算距离end_time最近并且存在的财报end_time时间
    nearest_time_point = get_near_year(end_time)
    # 2.加载已有类型结果文件.
    type_res_df = pd.read_csv(TYPE_RESULT_FILE_PATH)
    # 3.查找
    result = type_res_df[(type_res_df['股票代码'] == stock_code) & (type_res_df['报告期'] == int(nearest_time_point))]
    if not result.empty:
        return result["企业类型"].values[0]
    # 4.加载已有的财报数据文件，使用规则进行计算
    df_base_clean, df_year_end = load_and_preprocess_data(FIN_DATA_FILE_PATH, nearest_time_point)
    df_judge = calculate_judge_indicators(df_base_clean, df_year_end, stock_code, nearest_time_point)
    mid_company_type = df_judge.apply(judge_enterprise_type, axis=1)
    company_type = mid_company_type.values[0]
    return company_type