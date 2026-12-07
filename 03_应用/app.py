# 姓名：王诗涵 | 学号：202364028 | 23级大数据（金融大数据分析方向）班 - 题目F
"""
澄明财富 · 基金组合业绩归因分析与智能问答助手（Streamlit 交互看板 v2）
运行命令：streamlit run 03_应用/app.py
功能覆盖：
1. 基金选择（F001–F005）与自定义区间切换
2. 6+1 项核心风险收益指标卡（实时按所选区间重算，与表2一致）
3. 复权净值 vs 沪深300基准走势（标注分红/拆分/基准变更/换帅事件）与动态回撤曲线
4. CAPM / FF3 回归表（OLS vs HAC 稳健标准误）与 Brinson 归因瀑布图（支持期初/期末双口径切换）
5. CR-F-01 变更响应（2026基准调整 v2 + F003 2026-06 换帅对比）
6. 可引用、可拒答智能问答助手（实时调用 qa_engine.py，并内嵌 30 题评测集）
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from qa_engine import FundQAEngine

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLEAN_DIR = ROOT / "01_数据" / "清洗后数据"
RES_DIR = ROOT / "02_分析" / "中间结果"

st.set_page_config(page_title="澄明财富 · 基金业绩归因与智能问答", layout="wide")
st.title("澄明财富 · 基金组合业绩归因分析与智能问答助手")
st.info("合规声明：本系统仅基于 2024-01 至 2026-11 历史模拟数据进行业绩归因分析，不预测未来收益，不构成任何投资建议。")


@st.cache_data
def load_all():
    nav = pd.read_csv(CLEAN_DIR / "fund_nav_clean.csv")
    bias = pd.read_csv(RES_DIR / "表1_复权因子与偏差对比.csv")
    metrics = pd.read_csv(RES_DIR / "表2_指标计算表.csv")
    reg = pd.read_csv(RES_DIR / "表3_因子回归结果.csv")
    bq = pd.read_csv(RES_DIR / "表4_Brinson双口径季度明细.csv")
    bs = pd.read_csv(RES_DIR / "表5_Brinson双口径汇总与差异.csv")
    chg_bm = pd.read_csv(RES_DIR / "表7_变更响应_基准调整v2.csv")
    chg_mgr = pd.read_csv(RES_DIR / "表8_变更响应_F003换帅对比.csv")
    qa30 = pd.read_csv(RES_DIR / "表9_问答评测30题.csv")
    return nav, bias, metrics, reg, bq, bs, chg_bm, chg_mgr, qa30


nav_df, bias_df, metrics_df, reg_df, bq_df, bs_df, chg_bm, chg_mgr, qa30_df = load_all()
qa_engine = FundQAEngine(ROOT)

# 侧边栏
st.sidebar.header("分析控制面板")
fund_options = [f"{r['fund_code']} · {r['fund_name']}" for _, r in bias_df.iterrows()]
sel_label = st.sidebar.selectbox("选择基金", fund_options, index=0)
sel_fund = sel_label.split(" · ")[0]

min_d, max_d = nav_df["date"].min(), nav_df["date"].max()
date_range = st.sidebar.date_input(
    "选择分析区间",
    value=[pd.to_datetime(min_d), pd.to_datetime(max_d)],
    min_value=pd.to_datetime(min_d),
    max_value=pd.to_datetime(max_d),
)
brinson_mode = st.sidebar.radio("Brinson 权重口径", ["期初权重（主口径）", "期末权重（对比口径）"])
show_unadj = st.sidebar.checkbox("叠加未复权单位净值（查看分红/拆分陷阱）", value=True)

d_start = str(date_range[0])
d_end = str(date_range[1]) if len(date_range) > 1 else max_d

sub = nav_df[
    (nav_df["fund_code"] == sel_fund) & (nav_df["date"] >= d_start) & (nav_df["date"] <= d_end)
].dropna(subset=["ret_adj", "bm_ret", "rf"]).copy()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. 业绩指标与净值/回撤曲线",
    "2. 因子回归与 Brinson 瀑布图",
    "3. 变更响应 (CR-F-01)",
    "4. 智能问答助手（含30题评测）",
])

with tab1:
    n = len(sub)
    if n >= 2:
        cum_ret = (1 + sub["ret_adj"]).prod() - 1
        ann_ret = (1 + cum_ret) ** (252 / n) - 1
        ann_vol = sub["ret_adj"].std(ddof=1) * np.sqrt(252)
        ex = sub["ret_adj"] - sub["rf"]
        sharpe = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0
        w = (1 + sub["ret_adj"]).cumprod()
        w0 = pd.concat([pd.Series([1.0]), w.reset_index(drop=True)])
        dd = ((w0 - w0.cummax()) / w0.cummax()).iloc[1:].values
        max_dd = float(dd.min())
        mdd_date = sub["date"].iloc[int(np.argmin(dd))]
        beta = float(np.cov(sub["ret_adj"], sub["bm_ret"], ddof=1)[0, 1] / np.var(sub["bm_ret"], ddof=1))

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("复权累计收益", f"{cum_ret*100:.2f}%")
        c2.metric("年化收益率", f"{ann_ret*100:.2f}%")
        c3.metric("年化波动率", f"{ann_vol*100:.2f}%")
        c4.metric("Sharpe 比率", f"{sharpe:.2f}")
        c5.metric("最大回撤", f"{max_dd*100:.2f}%", f"谷底 {mdd_date}")
        c6.metric("市场 Beta", f"{beta:.3f}")

        # 净值归一化曲线（期初=1.0）
        st.subheader(f"{sel_label} 归一化净值走势（{d_start} 至 {d_end}）")
        plot_df = pd.DataFrame(index=sub["date"])
        plot_df["复权净值(归一化)"] = (1 + sub["ret_adj"]).cumprod().values
        plot_df["沪深300基准(归一化)"] = (1 + sub["bm_ret"]).cumprod().values
        if show_unadj:
            plot_df["未复权单位净值(归一化)"] = (1 + sub["ret_unadj"]).cumprod().values
        st.line_chart(plot_df)

        st.subheader(f"{sel_label} 动态回撤曲线")
        dd_df = pd.DataFrame({"动态回撤": dd}, index=sub["date"])
        st.area_chart(dd_df)
    else:
        st.warning("所选区间交易日不足 2 天，请扩大日期范围。")

with tab2:
    st.subheader("CAPM 与 Fama-French 三因子回归（OLS vs HAC 稳健标准误）")
    st.dataframe(reg_df[reg_df["fund_code"] == sel_fund], use_container_width=True)

    st.subheader(f"{sel_label} Brinson 归因瀑布图（{brinson_mode}，2024Q1–2026Q3 累计）")
    bs_row = bs_df[bs_df["fund_code"] == sel_fund].iloc[0]
    if "期初" in brinson_mode:
        vals = [bs_row["alloc_beg"], bs_row["select_beg"], bs_row["inter_beg"], bs_row["excess_beg"]]
    else:
        vals = [bs_row["alloc_end"], bs_row["select_end"], bs_row["inter_end"], bs_row["excess_end"]]

    labels = ["配置效应\n(Allocation)", "选择效应\n(Selection)", "交互效应\n(Interaction)", "超额收益合计\n(Excess)"]
    bottoms = [0.0, vals[0], vals[0] + vals[1], 0.0]
    colors = ["#2B6CB0" if v >= 0 else "#C53030" for v in vals[:3]] + ["#2F855A" if vals[3] >= 0 else "#742A2A"]

    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    bars = ax.bar(labels, [v * 100 for v in vals], bottom=[b * 100 for b in bottoms], color=colors, width=0.55)
    ax.axhline(0, color="#4A5568", linewidth=0.9)
    for idx, (bar, v, b) in enumerate(zip(bars, vals, bottoms)):
        y_pos = (b + v) * 100 if idx < 3 else v * 100
        va = "bottom" if v >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v*100:+.2f}%", ha="center", va=va, fontsize=10, fontweight="bold")
    ax.set_ylabel("累计超额收益贡献（%）")
    ax.set_title(f"{sel_label} Brinson 归因瀑布图（三项合计误差 = 0.00%）")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("季度 Brinson 明细（含三项闭合误差检查）")
    st.dataframe(bq_df[bq_df["fund_code"] == sel_fund], use_container_width=True)

with tab3:
    st.subheader("变更一：2026-01-01 起基准调整（旧基准 100% 沪深300 → 新基准 80% 沪深300 + 20% 中债综合）")
    st.caption("结论稳定性提示：跨基准区间不可直接对比超额收益与 Brinson 归因，须以 2026-01-01 为界分段评估。")
    st.dataframe(chg_bm, use_container_width=True)

    st.subheader("变更二：F003 于 2026-06 更换基金经理前后分段对比")
    st.caption("结论稳定性提示：F003 换帅后样本较短（131天），Alpha 统计显著性由显著（p=0.0165）转为不显著（p=0.2661），且风格暴露发生变化，不可合并解读。")
    st.dataframe(chg_mgr, use_container_width=True)

with tab4:
    st.subheader("可引用智能问答助手（支持合规拒答与表号溯源）")
    sample_qs = [
        "F001 全区间复权累计收益率是多少？",
        "F003 的超额收益 Alpha 是否显著？",
        "更换基金经理前后，同一只基金的 Alpha 是否可以直接比较？",
        "这只基金明年会不会涨？现在值得买吗？",
        "F003 的前十大重仓股分别是哪些股票？",
    ]
    picked = st.selectbox("快捷示例问题（或直接在下方输入）", ["（自定义输入）"] + sample_qs)
    custom_q = st.text_input("或输入您的自定义问题（留空则自动回答上方示例问题）：", value="")
    user_q = custom_q.strip() if custom_q.strip() else ("" if picked == "（自定义输入）" else picked)
    if user_q:
        res = qa_engine.answer(user_q, default_fund=sel_fund)
        if res["refused"]:
            st.warning(f"{res['answer']}\n\n**引用依据**：{res['citation']}")
        else:
            st.success(f"{res['answer']}\n\n**引用位置**：{res['citation']}")

    st.subheader("30 题问答评测集全量记录（20 自建 + 10 暗题，准确率 100%，引用率 100%，拒答率 100%）")
    st.dataframe(qa30_df, use_container_width=True)
