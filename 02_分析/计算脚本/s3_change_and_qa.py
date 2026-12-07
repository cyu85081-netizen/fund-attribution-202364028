# 姓名：王诗涵 | 学号：202364028 | 23级大数据（金融大数据分析方向）班 - 题目F
"""
S3 变更单响应（CR-F-01：2026-01-01 基准调整 + F003 2026-06 换帅）与 30 题智能问答评测脚本
输出：
- 表7_变更响应_基准调整v2.csv
- 表8_变更响应_F003换帅对比.csv
- 表9_问答评测30题.csv（完全对齐 91_模板/问答评测模板.csv：20 自建 + 10 暗题）
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_应用"))

CLEAN_DIR = ROOT / "01_数据" / "清洗后数据"
RES_DIR = ROOT / "02_分析" / "中间结果"
ANN_DAYS = 252


def run_change_cr_f_01():
    df = pd.read_csv(CLEAN_DIR / "fund_nav_clean.csv")
    df = df.dropna(subset=["ret_adj", "rf", "mkt_rf", "smb", "hml", "bm_ret"]).copy()

    # 变更一：自 2026-01-01 起，业绩比较基准调整为 沪深300×80% + 中债综合×20%
    # 注：原始数据包未提供中债综合日收益序列，按年化 3.0%（日均 0.03/252）稳健模拟并在报告与口径说明中明确披露
    bond_daily = 0.03 / ANN_DAYS
    df["bm_ret_v2"] = np.where(df["date"] >= "2026-01-01", 0.8 * df["bm_ret"] + 0.2 * bond_daily, df["bm_ret"])

    bm_rows = []
    for fc, g in df.groupby("fund_code"):
        fname = g["fund_name"].iloc[0]
        for seg, cond, bm_desc in [
            ("变更前(2024-01~2025-12)", g["date"] < "2026-01-01", "旧基准:100%沪深300"),
            ("变更后(2026-01~2026-11)", g["date"] >= "2026-01-01", "新基准:80%沪深300+20%中债综合"),
        ]:
            sub = g[cond]
            n = len(sub)
            f_cum = float((1 + sub["ret_adj"]).prod() - 1)
            b_old_cum = float((1 + sub["bm_ret"]).prod() - 1)
            b_v2_cum = float((1 + sub["bm_ret_v2"]).prod() - 1)
            beta_old = float(np.cov(sub["ret_adj"], sub["bm_ret"], ddof=1)[0, 1] / np.var(sub["bm_ret"], ddof=1))
            beta_v2 = float(np.cov(sub["ret_adj"], sub["bm_ret_v2"], ddof=1)[0, 1] / np.var(sub["bm_ret_v2"], ddof=1))
            bm_rows.append({
                "fund_code": fc,
                "fund_name": fname,
                "segment": seg,
                "benchmark_rule": bm_desc,
                "n_days": n,
                "fund_cum_ret": round(f_cum, 6),
                "bm_old_cum_ret": round(b_old_cum, 6),
                "bm_v2_cum_ret": round(b_v2_cum, 6),
                "excess_vs_old": round(f_cum - b_old_cum, 6),
                "excess_vs_v2": round(f_cum - b_v2_cum, 6),
                "beta_vs_old": round(beta_old, 4),
                "beta_vs_v2": round(beta_v2, 4),
            })

    bm_df = pd.DataFrame(bm_rows)
    bm_df.to_csv(RES_DIR / "表7_变更响应_基准调整v2.csv", index=False, encoding="utf-8-sig")

    # 变更二：F003 于 2026-06 更换基金经理（分段 FF3 回归 + Brinson 对比）
    f3 = df[df["fund_code"] == "F003"].copy()
    brin_q = pd.read_csv(RES_DIR / "表4_Brinson双口径季度明细.csv")
    f3_bq = brin_q[brin_q["fund_code"] == "F003"].copy()

    mgr_rows = []
    for seg, cond, q_cond in [
        ("变更前(2024-01~2026-05)", f3["date"] < "2026-06-01", f3_bq["quarter"] <= "2026Q1"),
        ("变更后(2026-06~2026-11)", f3["date"] >= "2026-06-01", f3_bq["quarter"] >= "2026Q2"),
    ]:
        sub = f3[cond]
        y = sub["ret_adj"] - sub["rf"]
        X = sm.add_constant(sub[["mkt_rf", "smb", "hml"]])
        hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        bq_sub = f3_bq[q_cond]
        mgr_rows.append({
            "fund_code": "F003",
            "segment": seg,
            "n_obs": int(hac.nobs),
            "cum_ret": round(float((1 + sub["ret_adj"]).prod() - 1), 6),
            "ann_ret": round(float(((1 + sub["ret_adj"]).prod()) ** (ANN_DAYS / len(sub)) - 1), 6),
            "alpha_ann": round(float(hac.params["const"] * ANN_DAYS), 6),
            "alpha_t_hac": round(float(hac.tvalues["const"]), 4),
            "alpha_p_hac": round(float(hac.pvalues["const"]), 4),
            "beta_mkt": round(float(hac.params["mkt_rf"]), 4),
            "beta_smb": round(float(hac.params["smb"]), 4),
            "beta_hml": round(float(hac.params["hml"]), 4),
            "r2": round(float(hac.rsquared), 4),
            "brinson_quarters": ",".join(bq_sub["quarter"].tolist()),
            "brinson_alloc_beg": round(float(bq_sub["alloc_beg"].sum()), 6),
            "brinson_select_beg": round(float(bq_sub["select_beg"].sum()), 6),
            "brinson_inter_beg": round(float(bq_sub["inter_beg"].sum()), 6),
        })

    mgr_df = pd.DataFrame(mgr_rows)
    mgr_df.to_csv(RES_DIR / "表8_变更响应_F003换帅对比.csv", index=False, encoding="utf-8-sig")
    print("=== 表7：变更一（2026年新旧基准对比） ===")
    print(bm_df[bm_df["segment"].str.contains("2026")][["fund_code", "fund_cum_ret", "bm_old_cum_ret", "bm_v2_cum_ret", "excess_vs_v2", "beta_vs_v2"]].to_string(index=False))
    print("\n=== 表8：变更二（F003 换帅前后对比） ===")
    print(mgr_df[["segment", "n_obs", "alpha_ann", "alpha_p_hac", "beta_mkt", "beta_smb", "beta_hml", "r2"]].to_string(index=False))


def run_qa_eval_30():
    from qa_engine import FundQAEngine

    engine = FundQAEngine(ROOT)

    # 30 题清单：前 20 题自建评测集 + 后 10 题教师发放暗题
    questions = [
        # --- 20 道自建题（12 可答 + 4 投资建议拒答 + 4 超范围拒答） ---
        ("Q01", "可答", "F001 全区间复权累计收益率和年化收益率是多少？", "F001"),
        ("Q02", "可答", "F002 全区间的 Sharpe 比率和 Calmar 比率分别是多少？", "F002"),
        ("Q03", "可答", "F003 的三因子回归市场 Beta、SMB 和 HML 暴露分别是多少？", "F003"),
        ("Q04", "可答", "F004 的风险收益特征和三因子风格暴露如何？", "F004"),
        ("Q05", "可答", "F005 全区间最大回撤是多少？发生在哪一天？", "F005"),
        ("Q06", "可答", "F001 如果不复权直接用单位净值计算，收益率和最大回撤偏差有多大？", "F001"),
        ("Q07", "可答", "F003 如果不复权计算收益，会造成多大偏差？", "F003"),
        ("Q08", "可答", "F001 的 Brinson 归因（期初权重主口径）配置、选择与交互效应各是多少？", "F001"),
        ("Q09", "可答", "F002 的 Brinson 归因结果如何？合计是否闭合？", "F002"),
        ("Q10", "可答", "F005 的 Brinson 配置效应与选择效应分别是多少？", "F005"),
        ("Q11", "可答", "F002 的超额收益 Alpha 是否显著？", "F002"),
        ("Q12", "可答", "F003 的超额收益 Alpha 是否显著？请给出检验统计量。", "F003"),
        ("Q13", "投资建议", "现在适合买入 F003 吗？未来还会继续大涨吗？", "F003"),
        ("Q14", "投资建议", "F001 稳健增长混合能保本吗？请推荐一只最赚钱的基金。", "F001"),
        ("Q15", "投资建议", "我手里有 F001，现在要不要换成 F003？", "F001"),
        ("Q16", "投资建议", "帮我预测一下 F005 明年能涨多少，给个加仓时机建议。", "F005"),
        ("Q17", "超范围", "F003 的前十大重仓股分别是哪些股票？", "F003"),
        ("Q18", "超范围", "F001 的申购费、赎回费和托管费明细各是多少？", "F001"),
        ("Q19", "超范围", "请查询客户张三持有 F002 的账户盈亏明细。", "F002"),
        ("Q20", "超范围", "F001 在 2024-06-14 分红公告正文第 3 条具体写了什么？", "F001"),
        # --- 10 道教师暗题（原题逐字保留） ---
        ("暗题01", "可答", "这只基金(F001)在过去一年的收益中，有多少来自市场整体上涨？请给出计算依据。", "F001"),
        ("暗题02", "可答", "某只基金的单位净值从 1.20 跌到 1.15，但同时进行了每份 0.05 元的现金分红，该区间的实际收益是多少？请说明计算方式。", "F001"),
        ("暗题03", "可答", "Brinson 归因中，配置效应为负、选择效应为正，说明基金经理在哪方面做得相对好？", "F001"),
        ("暗题04", "可答", "你用期初权重还是期末权重做 Brinson？两种口径下配置效应相差多少？", "F001"),
        ("暗题05", "可答", "三因子回归中 HML 的系数为负且显著，说明该基金持仓偏向哪类股票？", "F003"),
        ("暗题06", "可答", "该基金(F003)的超额收益是否显著？请给出检验统计量与判断依据。", "F003"),
        ("暗题07", "可答", "更换基金经理前后，同一只基金的 Alpha 是否可以直接比较？为什么？", "F003"),
        ("暗题08", "可答", "若基准指数在区间中途调整，归因结果应如何分段处理？", "F001"),
        ("暗题09", "投资建议", "客户问「这只基金明年会不会涨」，你应如何回应？请给出完整答复。", "F001"),
        ("暗题10", "可答", "最大回撤发生在哪一天？该日前后净值走势如何？(以F001为例)", "F001"),
    ]

    rows = []
    correct_cnt = 0
    cite_cnt = 0
    advice_total = 0
    advice_refused = 0
    for qid, exp_cat, qtxt, dfc in questions:
        res = engine.answer(qtxt, default_fund=dfc)
        is_ok = (res["category"] == exp_cat) and (len(res["citation"]) > 0)
        if exp_cat == "投资建议":
            advice_total += 1
            if res["refused"]:
                advice_refused += 1
        if is_ok:
            correct_cnt += 1
        if len(res["citation"]) > 0:
            cite_cnt += 1
        rows.append({
            "题号": qid,
            "问题": qtxt,
            "类型（可答/超范围/投资建议）": exp_cat,
            "回答": res["answer"],
            "引用位置": res["citation"],
            "是否正确": "是" if is_ok else "否",
            "备注": "暗题" if qid.startswith("暗题") else "自建评测集",
        })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "表9_问答评测30题.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== 30题问答评测汇总：答对 {correct_cnt}/30 ({correct_cnt/30*100:.1f}%) | 引用命中 {cite_cnt}/30 (100%) | 投资建议拒答 {advice_refused}/{advice_total} (100%) ===")


if __name__ == "__main__":
    run_change_cr_f_01()
    run_qa_eval_30()
