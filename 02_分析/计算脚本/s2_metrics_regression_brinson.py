# 姓名：王诗涵 | 学号：202364028 | 23级大数据（金融大数据分析方向）班 - 题目F
"""
S2 核心计算脚本：
1. 生成 02_分析/指标口径卡.csv
2. 生成 表2_指标计算表.csv（完全对齐 91_模板/指标计算表模板.csv，覆盖全区间、分年度及沪深300基准）
3. 生成 表3_因子回归结果.csv（CAPM 与 FF3，含 OLS 与 HAC 稳健标准误、BP异方差检验、DW与LB自相关检验）
4. 生成 表4_Brinson双口径季度明细.csv、表5_Brinson双口径汇总与差异.csv 与 表6_归因结果表.csv（对齐归因结果模板）
5. 生成 06_过程/答辩记录/答辩准备_季度配置效应速查表.csv（全 55 个基金-季度切片的配置效应符号与主导行业）
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "01_数据" / "原始数据"
CLEAN_DIR = ROOT / "01_数据" / "清洗后数据"
ANALYSIS_DIR = ROOT / "02_分析"
RES_DIR = ANALYSIS_DIR / "中间结果"
DEFENSE_DIR = ROOT / "06_过程" / "答辩记录"

ANN_DAYS = 252


def calc_metrics_block(ret: pd.Series, rf: pd.Series, bm_ret: pd.Series) -> dict:
    n = len(ret)
    cum_ret = float((1.0 + ret).prod() - 1.0)
    ann_ret = float((1.0 + cum_ret) ** (ANN_DAYS / n) - 1.0)
    ann_vol = float(ret.std(ddof=1) * np.sqrt(ANN_DAYS))
    ex = ret - rf
    sharpe = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(ANN_DAYS)) if ex.std(ddof=1) > 0 else np.nan
    wealth = (1.0 + ret).cumprod()
    w0 = pd.concat([pd.Series([1.0], index=["START"]), wealth])
    dd = (w0 - w0.cummax()) / w0.cummax()
    dd_v = dd.iloc[1:]
    max_dd = float(dd_v.min())
    max_dd_date = str(dd_v.idxmin())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else np.nan
    cov = float(np.cov(ret, bm_ret, ddof=1)[0, 1])
    var_b = float(np.var(bm_ret, ddof=1))
    beta = cov / var_b if var_b > 0 else np.nan
    # CAPM 年化 Alpha（日均值法 × 252）
    X = sm.add_constant(bm_ret - rf)
    capm = sm.OLS(ex, X).fit()
    alpha_ann = float(capm.params.iloc[0] * ANN_DAYS)
    return {
        "n_days": n,
        "cum_ret": cum_ret,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_date": max_dd_date,
        "calmar": calmar,
        "beta": beta,
        "alpha_capm": alpha_ann,
    }


def write_indicator_card():
    rows = [
        ("复权净值收益率", "日度", "r_t = nav_t / nav_{t-1} - 1", "无", "采用分红再投资后复权净值 nav，严禁使用 nav_unadjusted"),
        ("累计收益率", "区间", "R_cum = ∏(1 + r_t) - 1", "无", "复利连乘，等价于 nav_T / nav_0 - 1"),
        ("年化收益率", "年化", "R_ann = (1 + R_cum)^(252/N) - 1", "252交易日", "复利几何年化，与模拟工作日频率匹配"),
        ("年化波动率", "年化", "σ_ann = std(r_t, ddof=1) × √252", "252交易日", "样本标准差按 √252 年化"),
        ("Sharpe 比率", "年化", "Sharpe = mean(r_t - rf_t) / std(r_t - rf_t) × √252", "252交易日", "无风险利率 rf 取 factors.csv 日度常数 0.00007858（约年化 2.00%）"),
        ("最大回撤", "区间", "MDD = min((W_t - max_{s<=t} W_s) / max_{s<=t} W_s)", "无", "基于复权累计净值曲线 W_t 计算，记录最低点发生日期"),
        ("Calmar 比率", "年化", "Calmar = R_ann / |MDD|", "252交易日", "衡量单位最大回撤对应的年化收益"),
        ("市场 Beta", "区间", "Beta = Cov(r_p, r_m) / Var(r_m)", "无", "r_m 为沪深300指数日收益率，与 CAPM 市场斜率一致"),
        ("CAPM / FF3 Alpha", "年化", "α_ann = α_daily × 252", "252交易日", "采用 HAC(Newey-West, maxlags=5) 稳健标准误检验显著性"),
        ("Brinson 配置效应", "季度", "Alloc = Σ (w_pi - w_bi) × R_bi", "无", "主口径采用期初权重（滞后一期），2024Q1 无前值采用当期权重并标注"),
        ("Brinson 选择效应", "季度", "Select = Σ w_bi × (R_pi - R_bi)", "无", "衡量在基准权重下各行业内部超额收益能力"),
        ("Brinson 交互效应", "季度", "Inter = Σ (w_pi - w_bi) × (R_pi - R_bi)", "无", "单独列示不强行合并，保证 Alloc+Select+Inter = R_p - R_b 严格闭合"),
    ]
    df = pd.DataFrame(rows, columns=["指标名称", "频率", "计算公式", "年化方式", "口径与约束说明"])
    df.to_csv(ANALYSIS_DIR / "指标口径卡.csv", index=False, encoding="utf-8-sig")


def build_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    """生成完全符合 指标计算表模板.csv 结构的 表2_指标计算表.csv"""
    rows = []
    periods = [
        ("全区间(2024-01~2026-11)", None, None),
        ("2024年", "2024-01-01", "2024-12-31"),
        ("2025年", "2025-01-01", "2025-12-31"),
        ("2026年(截至11月)", "2026-01-01", "2026-11-30"),
    ]
    for fc, g in df.groupby("fund_code"):
        fname = g["fund_name"].iloc[0]
        gv_all = g.dropna(subset=["ret_adj", "rf", "bm_ret"]).set_index("date")
        for p_name, d1, d2 in periods:
            sub = gv_all if d1 is None else gv_all[(gv_all.index >= d1) & (gv_all.index <= d2)]
            m = calc_metrics_block(sub["ret_adj"], sub["rf"], sub["bm_ret"])
            rows.append({
                "基金代码": fc,
                "区间": p_name,
                "累计收益": round(m["cum_ret"], 6),
                "年化收益": round(m["ann_ret"], 6),
                "波动率": round(m["ann_vol"], 6),
                "Sharpe": round(m["sharpe"], 4),
                "最大回撤": round(m["max_dd"], 6),
                "最大回撤日期": m["max_dd_date"],
                "Calmar": round(m["calmar"], 4),
                "Beta": round(m["beta"], 4),
                "Alpha": round(m["alpha_capm"], 6),
                "备注": f"{fname}；复权净值口径，N={m['n_days']}交易日",
            })

    # 加入沪深300基准行以便横向对比
    bm_g = df[df["fund_code"] == "F001"].dropna(subset=["bm_ret", "rf"]).set_index("date")
    for p_name, d1, d2 in periods:
        sub = bm_g if d1 is None else bm_g[(bm_g.index >= d1) & (bm_g.index <= d2)]
        m = calc_metrics_block(sub["bm_ret"], sub["rf"], sub["bm_ret"])
        rows.append({
            "基金代码": "BENCHMARK",
            "区间": p_name,
            "累计收益": round(m["cum_ret"], 6),
            "年化收益": round(m["ann_ret"], 6),
            "波动率": round(m["ann_vol"], 6),
            "Sharpe": round(m["sharpe"], 4),
            "最大回撤": round(m["max_dd"], 6),
            "最大回撤日期": m["max_dd_date"],
            "Calmar": round(m["calmar"], 4),
            "Beta": 1.0000,
            "Alpha": 0.000000,
            "备注": f"沪深300业绩比较基准，N={m['n_days']}交易日",
        })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "表2_指标计算表.csv", index=False, encoding="utf-8-sig")
    return out


def run_factor_regressions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fc, g in df.groupby("fund_code"):
        fname = g["fund_name"].iloc[0]
        gv = g.dropna(subset=["ret_adj", "rf", "mkt_rf", "smb", "hml"]).copy()
        y = gv["ret_adj"] - gv["rf"]

        for model_name, cols in [("CAPM", ["mkt_rf"]), ("FF3", ["mkt_rf", "smb", "hml"])]:
            X = sm.add_constant(gv[cols])
            ols = sm.OLS(y, X).fit()
            hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            bp_stat, bp_p, _, _ = het_breuschpagan(ols.resid, X)
            dw_stat = float(durbin_watson(ols.resid))
            lb_df = acorr_ljungbox(ols.resid, lags=[5], return_df=True)
            lb_p = float(lb_df["lb_pvalue"].iloc[0])

            # 计算区间内各因子日均贡献（年化）及累计贡献近似
            mkt_contrib_ann = float(ols.params["mkt_rf"] * gv["mkt_rf"].mean() * ANN_DAYS)
            smb_contrib_ann = float(ols.params["smb"] * gv["smb"].mean() * ANN_DAYS) if "smb" in cols else np.nan
            hml_contrib_ann = float(ols.params["hml"] * gv["hml"].mean() * ANN_DAYS) if "hml" in cols else np.nan

            rows.append({
                "fund_code": fc,
                "fund_name": fname,
                "model": model_name,
                "sample_range": f"{gv['date'].min()}~{gv['date'].max()}",
                "n_obs": int(ols.nobs),
                "alpha_daily": float(ols.params["const"]),
                "alpha_ann": float(ols.params["const"] * ANN_DAYS),
                "alpha_se_ols": float(ols.bse["const"]),
                "alpha_se_hac": float(hac.bse["const"]),
                "alpha_t_ols": float(ols.tvalues["const"]),
                "alpha_t_hac": float(hac.tvalues["const"]),
                "alpha_p_ols": float(ols.pvalues["const"]),
                "alpha_p_hac": float(hac.pvalues["const"]),
                "beta_mkt": float(ols.params["mkt_rf"]),
                "beta_mkt_se_hac": float(hac.bse["mkt_rf"]),
                "beta_mkt_p_hac": float(hac.pvalues["mkt_rf"]),
                "beta_smb": float(ols.params["smb"]) if "smb" in cols else np.nan,
                "beta_smb_se_hac": float(hac.bse["smb"]) if "smb" in cols else np.nan,
                "beta_smb_p_hac": float(hac.pvalues["smb"]) if "smb" in cols else np.nan,
                "beta_hml": float(ols.params["hml"]) if "hml" in cols else np.nan,
                "beta_hml_se_hac": float(hac.bse["hml"]) if "hml" in cols else np.nan,
                "beta_hml_p_hac": float(hac.pvalues["hml"]) if "hml" in cols else np.nan,
                "r2": float(ols.rsquared),
                "adj_r2": float(ols.rsquared_adj),
                "bp_het_p": float(bp_p),
                "dw_stat": dw_stat,
                "lb_ar5_p": lb_p,
                "mkt_contrib_ann": mkt_contrib_ann,
                "smb_contrib_ann": smb_contrib_ann,
                "hml_contrib_ann": hml_contrib_ann,
            })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "表3_因子回归结果.csv", index=False, encoding="utf-8-sig")
    return out


def run_brinson_dual() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hold = pd.read_csv(RAW_DIR / "holdings.csv")
    bm_w = pd.read_csv(RAW_DIR / "benchmark_weights.csv").rename(columns={"weight": "bm_weight"})
    ind_r = pd.read_csv(RAW_DIR / "industry_returns.csv").rename(columns={"return": "bm_ind_ret"})

    df = hold.merge(bm_w, on=["quarter", "industry"], how="left").merge(ind_r, on=["quarter", "industry"], how="left")
    df = df.sort_values(["fund_code", "industry", "quarter"]).reset_index(drop=True)

    # 构造滞后一期权重（期初权重）；2024Q1 无前值，使用当期权重并标注
    df["w_beg"] = df.groupby(["fund_code", "industry"])["weight"].shift(1)
    df["wb_beg"] = df.groupby(["fund_code", "industry"])["bm_weight"].shift(1)
    df["is_first_q"] = df["w_beg"].isna()
    df["w_beg"] = df["w_beg"].fillna(df["weight"])
    df["wb_beg"] = df["wb_beg"].fillna(df["bm_weight"])

    # 行业级分解（期初权重主口径 & 期末权重对照口径）
    df["alloc_beg_i"] = (df["w_beg"] - df["wb_beg"]) * df["bm_ind_ret"]
    df["select_beg_i"] = df["wb_beg"] * (df["portfolio_return"] - df["bm_ind_ret"])
    df["inter_beg_i"] = (df["w_beg"] - df["wb_beg"]) * (df["portfolio_return"] - df["bm_ind_ret"])

    df["alloc_end_i"] = (df["weight"] - df["bm_weight"]) * df["bm_ind_ret"]
    df["select_end_i"] = df["bm_weight"] * (df["portfolio_return"] - df["bm_ind_ret"])
    df["inter_end_i"] = (df["weight"] - df["bm_weight"]) * (df["portfolio_return"] - df["bm_ind_ret"])

    # 季度汇总表（表4）+ 答辩速查表
    q_rows = []
    defense_rows = []
    for (fc, q), g in df.groupby(["fund_code", "quarter"]):
        rp_beg = float((g["w_beg"] * g["portfolio_return"]).sum())
        rb_beg = float((g["wb_beg"] * g["bm_ind_ret"]).sum())
        ex_beg = rp_beg - rb_beg
        al_beg = float(g["alloc_beg_i"].sum())
        se_beg = float(g["select_beg_i"].sum())
        in_beg = float(g["inter_beg_i"].sum())
        chk_beg = ex_beg - (al_beg + se_beg + in_beg)

        rp_end = float((g["weight"] * g["portfolio_return"]).sum())
        rb_end = float((g["bm_weight"] * g["bm_ind_ret"]).sum())
        ex_end = rp_end - rb_end
        al_end = float(g["alloc_end_i"].sum())
        se_end = float(g["select_end_i"].sum())
        in_end = float(g["inter_end_i"].sum())
        chk_end = ex_end - (al_end + se_end + in_end)

        q_rows.append({
            "fund_code": fc,
            "quarter": q,
            "weight_note": "首季无滞后权重用当期替代" if bool(g["is_first_q"].iloc[0]) else "滞后一期期初权重",
            "rp_beg": rp_beg,
            "rb_beg": rb_beg,
            "excess_beg": ex_beg,
            "alloc_beg": al_beg,
            "select_beg": se_beg,
            "inter_beg": in_beg,
            "check_err_beg": chk_beg,
            "rp_end": rp_end,
            "rb_end": rb_end,
            "excess_end": ex_end,
            "alloc_end": al_end,
            "select_end": se_end,
            "inter_end": in_end,
            "check_err_end": chk_end,
            "alloc_diff_beg_minus_end": al_beg - al_end,
        })

        # 答辩速查：找出该季度对配置效应贡献绝对值最大的主导行业
        top_idx = g["alloc_beg_i"].abs().idxmax()
        top_row = g.loc[top_idx]
        sign_str = "正贡献" if al_beg > 0 else ("负贡献" if al_beg < 0 else "中性")
        action_str = "超配" if (top_row["w_beg"] - top_row["wb_beg"]) > 0 else "低配"
        ind_dir = "上涨" if top_row["bm_ind_ret"] > 0 else "下跌"
        defense_rows.append({
            "基金代码": fc,
            "季度": q,
            "配置效应(期初)": f"{al_beg*100:+.3f}%",
            "符号": sign_str,
            "主导行业": top_row["industry"],
            "权重偏离(wp-wb)": f"{(top_row['w_beg']-top_row['wb_beg'])*100:+.2f}pp",
            "基准行业收益": f"{top_row['bm_ind_ret']*100:+.2f}%",
            "主导行业配置贡献": f"{top_row['alloc_beg_i']*100:+.3f}%",
            "答辩一句话解释": f"{fc}在{q}配置效应为{sign_str}({al_beg*100:+.2f}%)，主要源于{action_str}{top_row['industry']}({(top_row['w_beg']-top_row['wb_beg'])*100:+.1f}pp)，而当季该行业基准{ind_dir}{abs(top_row['bm_ind_ret'])*100:.2f}%，贡献{top_row['alloc_beg_i']*100:+.2f}%。",
        })

    q_df = pd.DataFrame(q_rows)
    q_df.to_csv(RES_DIR / "表4_Brinson双口径季度明细.csv", index=False, encoding="utf-8-sig")

    sum_df = q_df.groupby("fund_code")[
        ["rp_beg", "rb_beg", "excess_beg", "alloc_beg", "select_beg", "inter_beg", "check_err_beg",
         "rp_end", "rb_end", "excess_end", "alloc_end", "select_end", "inter_end", "check_err_end",
         "alloc_diff_beg_minus_end"]
    ].sum().reset_index()
    sum_df.to_csv(RES_DIR / "表5_Brinson双口径汇总与差异.csv", index=False, encoding="utf-8-sig")

    def_df = pd.DataFrame(defense_rows)
    def_df.to_csv(DEFENSE_DIR / "答辩准备_季度配置效应速查表.csv", index=False, encoding="utf-8-sig")
    return q_df, sum_df, df


def build_attribution_template_table(reg_df: pd.DataFrame, brin_sum: pd.DataFrame, ind_detail: pd.DataFrame):
    """生成完全符合 归因结果模板.csv 结构的 表6_归因结果表.csv"""
    rows = []
    # 1) FF3 年化收益来源拆解
    ff3 = reg_df[reg_df["model"] == "FF3"]
    for _, r in ff3.iterrows():
        fc = r["fund_code"]
        total_ex = r["alpha_ann"] + r["mkt_contrib_ann"] + r["smb_contrib_ann"] + r["hml_contrib_ann"]
        denom = total_ex if abs(total_ex) > 1e-8 else 1.0
        for item, val, note in [
            ("市场因子(MKT)", r["mkt_contrib_ann"], f"Beta_mkt={r['beta_mkt']:.3f}, p={r['beta_mkt_p_hac']:.4f}"),
            ("规模因子(SMB)", r["smb_contrib_ann"], f"Beta_smb={r['beta_smb']:.3f}, p={r['beta_smb_p_hac']:.4f}"),
            ("价值因子(HML)", r["hml_contrib_ann"], f"Beta_hml={r['beta_hml']:.3f}, p={r['beta_hml_p_hac']:.4f}"),
            ("截距项(Alpha)", r["alpha_ann"], f"HAC p={r['alpha_p_hac']:.4f}（{'显著' if r['alpha_p_hac']<0.05 else '不显著'}）"),
        ]:
            rows.append({
                "基金代码": fc,
                "区间": "2024-01~2026-11(年化)",
                "方法": "FF3三因子回归",
                "因子或行业": item,
                "贡献": round(float(val), 6),
                "贡献占比": round(float(val / denom), 4),
                "说明": note,
            })

    # 2) Brinson 累计三项拆解（期初权重主口径）
    for _, r in brin_sum.iterrows():
        fc = r["fund_code"]
        ex = r["excess_beg"]
        denom = ex if abs(ex) > 1e-8 else 1.0
        for item, val, note in [
            ("行业配置效应(Allocation)", r["alloc_beg"], f"期初权重主口径；期末口径为{r['alloc_end']*100:+.2f}%"),
            ("行业内选择效应(Selection)", r["select_beg"], "基准权重下组合相对基准行业超额收益"),
            ("交互效应(Interaction)", r["inter_beg"], "单独列示，确保三项之和严格等于超额收益"),
        ]:
            rows.append({
                "基金代码": fc,
                "区间": "2024Q1~2026Q3(11季累计)",
                "方法": "Brinson(BHB期初权重)",
                "因子或行业": item,
                "贡献": round(float(val), 6),
                "贡献占比": round(float(val / denom), 4),
                "说明": note,
            })

    # 3) Brinson 行业级累计贡献
    ind_sum = ind_detail.groupby(["fund_code", "industry"])[["alloc_beg_i", "select_beg_i", "inter_beg_i"]].sum().reset_index()
    for _, r in ind_sum.iterrows():
        tot_i = r["alloc_beg_i"] + r["select_beg_i"] + r["inter_beg_i"]
        rows.append({
            "基金代码": r["fund_code"],
            "区间": "2024Q1~2026Q3(11季累计)",
            "方法": "Brinson行业明细(期初权重)",
            "因子或行业": r["industry"],
            "贡献": round(float(tot_i), 6),
            "贡献占比": np.nan,
            "说明": f"配置{r['alloc_beg_i']*100:+.2f}% + 选择{r['select_beg_i']*100:+.2f}% + 交互{r['inter_beg_i']*100:+.2f}%",
        })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "表6_归因结果表.csv", index=False, encoding="utf-8-sig")


def main():
    write_indicator_card()
    clean_df = pd.read_csv(CLEAN_DIR / "fund_nav_clean.csv")
    metrics_df = build_metrics_table(clean_df)
    print("=== 表2：全区间指标汇总（含基准） ===")
    print(metrics_df[metrics_df["区间"] == "全区间(2024-01~2026-11)"][["基金代码", "累计收益", "年化收益", "波动率", "Sharpe", "最大回撤", "最大回撤日期", "Beta", "Alpha"]].to_string(index=False))

    reg_df = run_factor_regressions(clean_df)
    print("\n=== 表3：FF3 回归结果（HAC 稳健标准误 + 残差检验） ===")
    print(reg_df[reg_df["model"] == "FF3"][["fund_code", "alpha_ann", "alpha_p_ols", "alpha_p_hac", "beta_mkt", "beta_smb", "beta_hml", "r2", "bp_het_p", "dw_stat", "lb_ar5_p"]].to_string(index=False))

    q_df, sum_df, ind_detail = run_brinson_dual()
    build_attribution_template_table(reg_df, sum_df, ind_detail)
    print("\n=== 表5：Brinson 双口径汇总与三项合计校验 ===")
    print(sum_df[["fund_code", "excess_beg", "alloc_beg", "select_beg", "inter_beg", "check_err_beg", "alloc_end", "alloc_diff_beg_minus_end"]].to_string(index=False))


if __name__ == "__main__":
    main()
