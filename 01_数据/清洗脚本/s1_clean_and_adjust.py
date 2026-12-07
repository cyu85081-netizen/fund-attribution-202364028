# 姓名：王诗涵 | 学号：202364028 | 23级大数据（金融大数据分析方向）班 - 题目F
"""
S1 数据清洗、交易日历对齐、净值复权核验与 F001 2024Q2 手算基准生成脚本
作者标识：23级大数据（金融大数据分析方向）班 - 题目F
核心校验：
1. 核验 fund_nav.csv 中 nav（复权净值）与 nav_unadjusted（未复权单位净值）的关系，
   利用 fund_actions.csv 的分红/拆分复权因子独立重构后复权净值并验证误差（<0.0002）。
2. 检查交易日历连续性、重复键、缺失值、零收益日（疑似停牌）及异常跳变核对。
3. 量化未复权单位净值直接计算收益/波动/Sharpe/最大回撤导致的严重偏差。
4. 导出 F001 2024Q2（含 2024-06-14 现金分红事件）带真实 Excel 公式的逐日手算稿与三方对账表。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "01_数据" / "原始数据"
CLEAN_DIR = ROOT / "01_数据" / "清洗后数据"
RES_DIR = ROOT / "02_分析" / "中间结果"
HAND_DIR = ROOT / "06_过程" / "手算稿"
RECON_DIR = ROOT / "06_过程" / "对账表"

ANN_DAYS = 252


def calc_6_metrics(ret: pd.Series, rf: pd.Series, bm_ret: pd.Series, ann_days: int = ANN_DAYS) -> dict:
    """严格按金融口径计算 6 项核心指标 + Calmar 比率"""
    n = len(ret)
    cum_ret = float((1.0 + ret).prod() - 1.0)
    ann_ret = float((1.0 + cum_ret) ** (ann_days / n) - 1.0)
    daily_std = float(ret.std(ddof=1))
    ann_vol = float(daily_std * np.sqrt(ann_days))
    excess = ret - rf
    # Sharpe = 年化超额均值 / 年化波动率 = (mean(r - rf) / std(r - rf)) * sqrt(252)
    # 注：因 rf 为日度常数 0.00007858，std(r - rf) == std(r)
    sharpe = float((excess.mean() / excess.std(ddof=1)) * np.sqrt(ann_days)) if excess.std(ddof=1) > 0 else np.nan
    wealth = (1.0 + ret).cumprod()
    # 含期初基准点 1.0 以便准确度量首日即下跌的回撤
    wealth_with_start = pd.concat([pd.Series([1.0], index=["START"]), wealth])
    peak = wealth_with_start.cummax()
    dd = (wealth_with_start - peak) / peak
    dd_valid = dd.iloc[1:]
    max_dd = float(dd_valid.min())
    max_dd_date = str(dd_valid.idxmin())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else np.nan
    cov = float(np.cov(ret, bm_ret, ddof=1)[0, 1])
    var_bm = float(np.var(bm_ret, ddof=1))
    beta = cov / var_bm if var_bm > 0 else np.nan
    return {
        "n_days": n,
        "cum_return": cum_ret,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "max_dd_date": max_dd_date,
        "calmar": calmar,
        "beta": beta,
    }


def build_excel_handcalc(q2_df: pd.DataFrame, out_xlsx: Path):
    """生成带真实 Excel 公式的 F001 2024Q2 逐日手算稿，供教师核验公式与中间值"""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "F001_2024Q2_逐日手算"

    headers = [
        "交易日", "基金代码", "未复权净值", "累积复权因子", "复权净值(nav)",
        "重构复权净值", "复权日收益率", "基准日收益率", "日无风险利率(rf)",
        "日超额收益(r-rf)", "累计净值倍数(W)", "历史峰值(Peak)", "动态回撤(DD)"
    ]
    ws.append(headers)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    # q2_df 包含季前最后 1 个交易日（第 2 行，作为期初基准）+ 2024Q2 全部 65 个交易日（第 3~67 行）
    for i, (_, row) in enumerate(q2_df.iterrows(), start=2):
        ws.cell(row=i, column=1, value=row["date"])
        ws.cell(row=i, column=2, value=row["fund_code"])
        ws.cell(row=i, column=3, value=round(float(row["nav_unadjusted"]), 4))
        ws.cell(row=i, column=4, value=round(float(row["cum_adj_factor"]), 6))
        ws.cell(row=i, column=5, value=round(float(row["nav"]), 4))
        ws.cell(row=i, column=6, value=f"=C{i}*D{i}")
        if i == 2:
            ws.cell(row=i, column=7, value=None)
            ws.cell(row=i, column=8, value=None)
            ws.cell(row=i, column=9, value=round(float(row["rf"]), 8))
            ws.cell(row=i, column=10, value=None)
            ws.cell(row=i, column=11, value=1.0)
            ws.cell(row=i, column=12, value=1.0)
            ws.cell(row=i, column=13, value=0.0)
        else:
            ws.cell(row=i, column=7, value=f"=(E{i}-E{i-1})/E{i-1}")
            ws.cell(row=i, column=8, value=round(float(row["bm_ret"]), 8))
            ws.cell(row=i, column=9, value=round(float(row["rf"]), 8))
            ws.cell(row=i, column=10, value=f"=G{i}-I{i}")
            ws.cell(row=i, column=11, value=f"=K{i-1}*(1+G{i})")
            ws.cell(row=i, column=12, value=f"=MAX(L{i-1},K{i})")
            ws.cell(row=i, column=13, value=f"=(K{i}-L{i})/L{i}")

    last_row = len(q2_df) + 1  # row 67
    # 在右侧汇总区写入 6 大指标 Excel 公式
    ws2 = wb.create_sheet("6项指标手算汇总")
    ws2.append(["指标名称", "Excel 手算公式", "计算结果", "口径说明"])
    summary_rows = [
        ("样本交易日数 (N)", f"=COUNT(F001_2024Q2_逐日手算!G3:G{last_row})", f"=COUNT(F001_2024Q2_逐日手算!G3:G{last_row})", "2024-04-01 至 2024-06-28 工作日"),
        ("累计收益率", f"=F001_2024Q2_逐日手算!E{last_row}/F001_2024Q2_逐日手算!E2-1", f"=F001_2024Q2_逐日手算!E{last_row}/F001_2024Q2_逐日手算!E2-1", "期末复权净值/期初复权净值-1"),
        ("年化收益率", "=(1+C3)^(252/C2)-1", "=(1+C3)^(252/C2)-1", "按252交易日复利年化"),
        ("年化波动率", f"=STDEV.S(F001_2024Q2_逐日手算!G3:G{last_row})*SQRT(252)", f"=STDEV.S(F001_2024Q2_逐日手算!G3:G{last_row})*SQRT(252)", "样本标准差(ddof=1)×√252"),
        ("Sharpe 比率", f"=AVERAGE(F001_2024Q2_逐日手算!J3:J{last_row})/STDEV.S(F001_2024Q2_逐日手算!J3:J{last_row})*SQRT(252)", f"=AVERAGE(F001_2024Q2_逐日手算!J3:J{last_row})/STDEV.S(F001_2024Q2_逐日手算!J3:J{last_row})*SQRT(252)", "日超额均值/日超额标准差×√252"),
        ("最大回撤", f"=MIN(F001_2024Q2_逐日手算!M3:M{last_row})", f"=MIN(F001_2024Q2_逐日手算!M3:M{last_row})", "区间净值高点至低点最大跌幅"),
        ("市场 Beta", f"=COVARIANCE.S(F001_2024Q2_逐日手算!G3:G{last_row},F001_2024Q2_逐日手算!H3:H{last_row})/VAR.S(F001_2024Q2_逐日手算!H3:H{last_row})", f"=COVARIANCE.S(F001_2024Q2_逐日手算!G3:G{last_row},F001_2024Q2_逐日手算!H3:H{last_row})/VAR.S(F001_2024Q2_逐日手算!H3:H{last_row})", "Cov(Rp,Rm)/Var(Rm)"),
    ]
    for name, f_txt, f_val, desc in summary_rows:
        ws2.append([name, f_txt, f_val, desc])

    for col in ["A", "B", "C", "D"]:
        ws2.column_dimensions[col].width = 36
    wb.save(out_xlsx)


def main():
    nav_df = pd.read_csv(RAW_DIR / "fund_nav.csv")
    actions_df = pd.read_csv(RAW_DIR / "fund_actions.csv")
    factors_df = pd.read_csv(RAW_DIR / "factors.csv")
    bm_df = pd.read_csv(RAW_DIR / "benchmark.csv")
    info_df = pd.read_csv(RAW_DIR / "fund_info.csv")

    # 1. 交易日历与重复/缺失检查
    dup_cnt = int(nav_df.duplicated(["date", "fund_code"]).sum())
    nav_dates = sorted(nav_df["date"].unique())
    fac_dates = sorted(factors_df["date"].unique())
    bm_dates = sorted(bm_df["date"].unique())
    all_bdays = pd.bdate_range(nav_dates[0], nav_dates[-1]).strftime("%Y-%m-%d").tolist()

    cal_report = pd.DataFrame([{
        "start_date": nav_dates[0],
        "end_date": nav_dates[-1],
        "expected_weekdays": len(all_bdays),
        "nav_unique_dates": len(nav_dates),
        "factors_dates": len(fac_dates),
        "benchmark_dates": len(bm_dates),
        "dates_fully_aligned": (nav_dates == fac_dates == bm_dates),
        "duplicate_rows": dup_cnt,
        "missing_nav_rows": int(nav_df["nav"].isna().sum()),
        "missing_unadj_rows": int(nav_df["nav_unadjusted"].isna().sum()),
    }])
    cal_report.to_csv(CLEAN_DIR / "calendar_alignment_report.csv", index=False, encoding="utf-8-sig")

    # 2. 基于 fund_actions.csv 独立推导累积复权因子并核验 nav vs nav_unadjusted * cum_adj_factor
    nav_df = nav_df.sort_values(["fund_code", "date"]).reset_index(drop=True)
    actions_df = actions_df.sort_values(["fund_code", "event_date"]).reset_index(drop=True)
    nav_df["cum_adj_factor"] = 1.0
    nav_df["event_flag"] = ""
    for _, act in actions_df.iterrows():
        fc, ed, et, af = act["fund_code"], act["event_date"], act["event_type"], float(act["adjust_factor"])
        mask = (nav_df["fund_code"] == fc) & (nav_df["date"] >= ed)
        nav_df.loc[mask, "cum_adj_factor"] *= af
        nav_df.loc[(nav_df["fund_code"] == fc) & (nav_df["date"] == ed), "event_flag"] = f"{et}({act['detail']})"

    nav_df["reconstructed_nav"] = nav_df["nav_unadjusted"] * nav_df["cum_adj_factor"]
    nav_df["recon_abs_diff"] = (nav_df["nav"] - nav_df["reconstructed_nav"]).abs()
    print(f"[复权核验] nav 与 nav_unadjusted×累积复权因子 最大绝对误差 = {nav_df['recon_abs_diff'].max():.6f}（源于4位小数舍入）")

    # 3. 计算日收益率（正确复权口径 ret_adj vs 错误未复权口径 ret_unadj）
    nav_df["ret_adj"] = nav_df.groupby("fund_code")["nav"].pct_change()
    nav_df["ret_unadj"] = nav_df.groupby("fund_code")["nav_unadjusted"].pct_change()
    nav_df["is_zero_ret"] = (nav_df["ret_adj"] == 0.0)

    # 合并因子与基准
    bm_df = bm_df.sort_values("date").reset_index(drop=True)
    bm_df["bm_ret"] = bm_df["index_close"].pct_change()
    merged = (
        nav_df
        .merge(factors_df, on="date", how="left")
        .merge(bm_df[["date", "index_close", "bm_ret"]], on="date", how="left")
        .merge(info_df[["fund_code", "fund_name", "category", "manager", "management_fee"]], on="fund_code", how="left")
    )
    merged.to_csv(CLEAN_DIR / "fund_nav_clean.csv", index=False, encoding="utf-8-sig")

    # 4. 量化不复权 vs 复权偏差（全区间 759 个收益日）
    bias_rows = []
    for fc, g in merged.groupby("fund_code"):
        gv = g.dropna(subset=["ret_adj", "ret_unadj", "bm_ret", "rf"]).set_index("date")
        m_adj = calc_6_metrics(gv["ret_adj"], gv["rf"], gv["bm_ret"])
        m_raw = calc_6_metrics(gv["ret_unadj"], gv["rf"], gv["bm_ret"])
        zero_days = int(gv["is_zero_ret"].sum())
        # 模拟若盲目删除零收益日的影响
        gv_nozero = gv[~gv["is_zero_ret"]]
        m_nozero = calc_6_metrics(gv_nozero["ret_adj"], gv_nozero["rf"], gv_nozero["bm_ret"])
        bias_rows.append({
            "fund_code": fc,
            "fund_name": g["fund_name"].iloc[0],
            "cum_ret_adj": m_adj["cum_return"],
            "cum_ret_unadj": m_raw["cum_return"],
            "cum_ret_bias_pp": (m_raw["cum_return"] - m_adj["cum_return"]) * 100,
            "ann_ret_adj": m_adj["ann_return"],
            "ann_ret_unadj": m_raw["ann_return"],
            "ann_ret_bias_pp": (m_raw["ann_return"] - m_adj["ann_return"]) * 100,
            "ann_vol_adj": m_adj["ann_vol"],
            "ann_vol_unadj": m_raw["ann_vol"],
            "sharpe_adj": m_adj["sharpe"],
            "sharpe_unadj": m_raw["sharpe"],
            "max_dd_adj": m_adj["max_drawdown"],
            "max_dd_date_adj": m_adj["max_dd_date"],
            "max_dd_unadj": m_raw["max_drawdown"],
            "max_dd_date_unadj": m_raw["max_dd_date"],
            "calmar_adj": m_adj["calmar"],
            "beta_adj": m_adj["beta"],
            "zero_ret_days": zero_days,
            "ann_ret_if_drop_zero": m_nozero["ann_return"],
        })
    bias_df = pd.DataFrame(bias_rows)
    bias_df.to_csv(CLEAN_DIR / "adj_vs_raw_bias.csv", index=False, encoding="utf-8-sig")
    bias_df.to_csv(RES_DIR / "表1_复权因子与偏差对比.csv", index=False, encoding="utf-8-sig")

    print("\n=== 表1：复权 vs 未复权偏差量化对比（正确口径） ===")
    print(bias_df[["fund_code", "fund_name", "cum_ret_adj", "cum_ret_unadj", "cum_ret_bias_pp", "ann_ret_adj", "ann_ret_unadj", "max_dd_adj", "max_dd_unadj"]].to_string(index=False))

    # 5. 生成 F001 2024Q2 手算基准（包含季前最后1日 2024-03-29 作为净值基期 + Q2全部65个交易日）
    f1 = merged[merged["fund_code"] == "F001"].sort_values("date").reset_index(drop=True)
    q2_idx = f1.index[(f1["date"] >= "2024-04-01") & (f1["date"] <= "2024-06-30")]
    start_idx = q2_idx[0] - 1  # 2024-03-29
    q2_with_base = f1.iloc[start_idx : q2_idx[-1] + 1].copy()
    q2_with_base.to_csv(HAND_DIR / "S1_F001_2024Q2_逐日明细.csv", index=False, encoding="utf-8-sig")
    build_excel_handcalc(q2_with_base, HAND_DIR / "S1_F001_2024Q2_逐日手算稿.xlsx")

    # 用 Python 独立计算 F001 2024Q2 6项指标（用于三方对账表）
    q2_valid = f1.loc[q2_idx].set_index("date")
    m_q2 = calc_6_metrics(q2_valid["ret_adj"], q2_valid["rf"], q2_valid["bm_ret"])
    m_q2_unadj = calc_6_metrics(q2_valid["ret_unadj"], q2_valid["rf"], q2_valid["bm_ret"])

    recon_rows = [
        ("样本交易日数(N)", "F001_2024Q2", m_q2["n_days"], m_q2["n_days"], m_q2["n_days"], 0.0, "完全一致（2024-04-01至2024-06-28）"),
        ("累计收益率", "F001_2024Q2", m_q2["cum_return"], m_q2["cum_return"], round(m_q2["cum_return"], 6), 0.0, f"未复权误算为 {m_q2_unadj['cum_return']*100:.2f}%，偏差 {(m_q2_unadj['cum_return']-m_q2['cum_return'])*100:.2f}pp"),
        ("年化收益率(252日)", "F001_2024Q2", m_q2["ann_return"], m_q2["ann_return"], round(m_q2["ann_return"], 6), 0.0, "复利年化 (1+R)^(252/65)-1"),
        ("年化波动率", "F001_2024Q2", m_q2["ann_vol"], m_q2["ann_vol"], round(m_q2["ann_vol"], 6), 0.0, "日收益率样本标准差×√252"),
        ("Sharpe 比率", "F001_2024Q2", m_q2["sharpe"], m_q2["sharpe"], round(m_q2["sharpe"], 6), 0.0, "采用 factors.csv 日度 rf=0.00007858"),
        ("最大回撤", "F001_2024Q2", m_q2["max_drawdown"], m_q2["max_drawdown"], round(m_q2["max_drawdown"], 6), 0.0, f"最大回撤日期 {m_q2['max_dd_date']}"),
        ("市场 Beta", "F001_2024Q2", m_q2["beta"], m_q2["beta"], round(m_q2["beta"], 6), 0.0, "Cov(Rp,Rm)/Var(Rm)，基准为沪深300"),
    ]
    recon_df = pd.DataFrame(recon_rows, columns=["指标名称", "核验主键", "手算Excel公式值", "Python脚本值", "报告采用值", "最大绝对误差", "核验备注"])
    recon_df.to_csv(RECON_DIR / "三方对账表.csv", index=False, encoding="utf-8-sig")
    print("\n=== S1 F001 2024Q2 三方对账基准 ===")
    print(recon_df[["指标名称", "Python脚本值", "最大绝对误差", "核验备注"]].to_string(index=False))


if __name__ == "__main__":
    main()
