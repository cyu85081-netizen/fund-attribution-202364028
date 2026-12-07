# 姓名：王诗涵 | 学号：202364028 | 23级大数据（金融大数据分析方向）班 - 题目F
"""
S4 出版级图表生成脚本（严格满足 13 条绘图规范）
- 导出 PNG，300 dpi，宽度 ≥ 1800 px（满足 ≥150 dpi & ≥1200 px）
- 中文、负号、百分号正常显示；色盲友好配色；数值与中间结果表完全一致
输出至 02_分析/中间结果/图表/：
  图1_五只基金复权净值与基准走势.png
  图2_五只基金动态回撤曲线.png
  图3_Brinson业绩归因瀑布图.png
  图4_不复权与复权净值偏差对比.png
  图5_F003基金经理变更前后风格与Alpha对比.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mtick

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "01_数据" / "清洗后数据"
RES_DIR = ROOT / "02_分析" / "中间结果"
CHART_DIR = RES_DIR / "图表"
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 色盲友好 Okabe-Ito 衍生配色
PALETTE = {
    "F001": "#0072B2",  # 深蓝
    "F002": "#E69F00",  # 琥珀橙
    "F003": "#D55E00",  # 朱红（领跑基金突出）
    "F004": "#009E73",  # 蓝绿
    "F005": "#CC79A7",  # 紫粉
    "BM": "#4A5568",    # 深灰（基准）
}


def plot_fig1_nav(nav: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)
    for fc, g in nav.groupby("fund_code"):
        g = g.sort_values("date")
        dt = pd.to_datetime(g["date"])
        norm = g["nav"] / g["nav"].iloc[0]
        fname = g["fund_name"].iloc[0]
        lw = 2.4 if fc == "F003" else 1.6
        ax.plot(dt, norm, label=f"{fc} {fname} ({(norm.iloc[-1]-1)*100:+.1f}%)", color=PALETTE[fc], linewidth=lw)

    bm = nav[nav["fund_code"] == "F001"].sort_values("date")
    dt_bm = pd.to_datetime(bm["date"])
    bm_norm = bm["index_close"] / bm["index_close"].iloc[0]
    ax.plot(dt_bm, bm_norm, label=f"沪深300基准 ({(bm_norm.iloc[-1]-1)*100:+.1f}%)", color=PALETTE["BM"], linestyle="--", linewidth=2.0)

    # 标注变更节点
    ax.axvline(pd.to_datetime("2026-01-01"), color="#718096", linestyle=":", linewidth=1.2)
    ax.text(pd.to_datetime("2026-01-06"), 4.45, "2026-01-01\n基准调整生效", fontsize=8.5, color="#4A5568", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axvline(pd.to_datetime("2026-06-01"), color="#C53030", linestyle=":", linewidth=1.2)
    ax.text(pd.to_datetime("2026-06-06"), 3.05, "2026-06\nF003换帅", fontsize=8.5, color="#C53030", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    ax.set_title("图1  五只基金复权净值与沪深300基准归一化走势（2024-01-02 至 2026-11-30，期初=1.0）", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("交易日期（年-月）", fontsize=10)
    ax.set_ylabel("归一化复权净值（倍，期初=1.0）", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "图1_五只基金复权净值与基准走势.png", dpi=300)
    plt.close(fig)


def plot_fig2_drawdown(nav: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=300)
    for fc, g in nav.groupby("fund_code"):
        g = g.sort_values("date")
        dt = pd.to_datetime(g["date"])
        w = g["nav"] / g["nav"].iloc[0]
        dd = (w - w.cummax()) / w.cummax() * 100
        fname = g["fund_name"].iloc[0]
        ax.plot(dt, dd, label=f"{fc} {fname} (MDD {dd.min():.2f}%)", color=PALETTE[fc], linewidth=1.6)

    bm = nav[nav["fund_code"] == "F001"].sort_values("date")
    dt_bm = pd.to_datetime(bm["date"])
    wb = bm["index_close"] / bm["index_close"].iloc[0]
    ddb = (wb - wb.cummax()) / wb.cummax() * 100
    ax.plot(dt_bm, ddb, label=f"沪深300基准 (MDD {ddb.min():.2f}%)", color=PALETTE["BM"], linestyle="--", linewidth=1.8)

    ax.set_title("图2  五只基金与基准动态回撤曲线（复权口径，2024-01-02 至 2026-11-30）", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("交易日期（年-月）", fontsize=10)
    ax.set_ylabel("回撤幅度（%）", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "图2_五只基金动态回撤曲线.png", dpi=300)
    plt.close(fig)


def plot_fig3_brinson_waterfall(brin_s: pd.DataFrame):
    """5只基金并排 Brinson 归因瀑布图（期初权重主口径）+ 双口径配置效应对比"""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    # 左图：F001 与 F003 代表性瀑布图（以 F003 为例清晰展示三项闭合）
    ax = axes[0]
    r = brin_s[brin_s["fund_code"] == "F003"].iloc[0]
    vals = [r["alloc_beg"] * 100, r["select_beg"] * 100, r["inter_beg"] * 100, r["excess_beg"] * 100]
    bottoms = [0.0, vals[0], vals[0] + vals[1], 0.0]
    labels = ["配置效应\n(Alloc)", "选择效应\n(Select)", "交互效应\n(Inter)", "超额收益合计\n(Excess)"]
    colors = ["#0072B2" if v >= 0 else "#D55E00" for v in vals[:3]] + ["#4A5568"]
    bars = ax.bar(labels, vals, bottom=bottoms, color=colors, width=0.55)
    ax.axhline(0, color="#2D3748", linewidth=0.9)
    for i, (b, v, bot) in enumerate(zip(bars, vals, bottoms)):
        y = bot + v if i < 3 else v
        va = "bottom" if v >= 0 else "top"
        offset = 0.25 if v >= 0 else -0.35
        ax.text(b.get_x() + b.get_width() / 2, y + offset, f"{v:+.2f}%", ha="center", va=va, fontsize=9, fontweight="bold")
    ax.set_title("F003 Brinson 归因瀑布图（期初权重，11季累计）", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("超额收益贡献（%）", fontsize=9.5)
    ax.set_ylim(-10.5, 4.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 右图：5只基金期初权重 vs 期末权重配置效应对比
    ax2 = axes[1]
    x = np.arange(len(brin_s))
    w = 0.36
    b1 = ax2.bar(x - w / 2, brin_s["alloc_beg"] * 100, width=w, label="期初权重（主口径）", color="#0072B2")
    b2 = ax2.bar(x + w / 2, brin_s["alloc_end"] * 100, width=w, label="期末权重（对比口径）", color="#E69F00")
    ax2.axhline(0, color="#2D3748", linewidth=0.9)
    for bars_grp in (b1, b2):
        for bar in bars_grp:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + (0.12 if h >= 0 else -0.15), f"{h:+.2f}%", ha="center", va=va, fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(brin_s["fund_code"])
    ax2.set_title("五只基金配置效应双口径对比（2024Q1–2026Q3）", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("累计配置效应（%）", fontsize=9.5)
    ax2.set_ylim(-3.5, 4.2)
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("图3  Brinson 业绩归因瀑布图（三项严格闭合）与期初/期末双口径配置效应对比", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "图3_Brinson业绩归因瀑布图.png", dpi=300)
    plt.close(fig)


def plot_fig4_adj_bias(bias: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)
    x = np.arange(len(bias))
    w = 0.36

    ax1 = axes[0]
    b1 = ax1.bar(x - w / 2, bias["ann_ret_adj"] * 100, width=w, label="复权年化收益（正确）", color="#0072B2")
    b2 = ax1.bar(x + w / 2, bias["ann_ret_unadj"] * 100, width=w, label="未复权年化收益（错误）", color="#D55E00")
    ax1.axhline(0, color="#2D3748", linewidth=0.9)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + (1.0 if h >= 0 else -2.8), f"{h:+.1f}%", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bias["fund_code"])
    ax1.set_ylabel("年化收益率（%）")
    ax1.set_title("年化收益率：复权 vs 未复权")
    ax1.set_ylim(-22, 62)
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    b3 = ax2.bar(x - w / 2, bias["max_dd_adj"] * 100, width=w, label="复权最大回撤（真实）", color="#009E73")
    b4 = ax2.bar(x + w / 2, bias["max_dd_unadj"] * 100, width=w, label="未复权最大回撤（扭曲）", color="#CC79A7")
    for grp in (b3, b4):
        for bar in grp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h - 2.6, f"{h:.1f}%", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bias["fund_code"])
    ax2.set_ylabel("最大回撤（%）")
    ax2.set_title("最大回撤：复权 vs 未复权")
    ax2.set_ylim(-75, 5)
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("图4  未复权单位净值直接计算的收益与最大回撤偏差量化对比（2024-01 至 2026-11）", fontsize=11.8, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "图4_不复权与复权净值偏差对比.png", dpi=300)
    plt.close(fig)


def plot_fig5_f003_manager(chg_mgr: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.8, 4.5), dpi=300)
    metrics_labels = ["年化Alpha\n(×100%)", "市场Beta\n(MKT)", "规模暴露\n(SMB)", "价值暴露\n(HML)", "拟合优度\n(R²)"]
    pre = chg_mgr.iloc[0]
    post = chg_mgr.iloc[1]
    v_pre = [pre["alpha_ann"], pre["beta_mkt"], pre["beta_smb"], pre["beta_hml"], pre["r2"]]
    v_post = [post["alpha_ann"], post["beta_mkt"], post["beta_smb"], post["beta_hml"], post["r2"]]

    x = np.arange(len(metrics_labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, v_pre, width=w, label=f"变更前(2024-01~2026-05, N={int(pre['n_obs'])}, p={pre['alpha_p_hac']:.4f})", color="#0072B2")
    b2 = ax.bar(x + w / 2, v_post, width=w, label=f"变更后(2026-06~2026-11, N={int(post['n_obs'])}, p={post['alpha_p_hac']:.4f})", color="#D55E00")
    ax.axhline(0, color="#2D3748", linewidth=0.9)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.03 if h >= 0 else -0.07), f"{h:+.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("估计系数值 / 比例（小数口径）")
    ax.set_title("图5  CR-F-01 变更响应：F003 于 2026-06 更换基金经理前后 FF3 因子暴露与 Alpha 对比", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylim(-0.48, 1.55)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "图5_F003基金经理变更前后风格与Alpha对比.png", dpi=300)
    plt.close(fig)


def main():
    nav = pd.read_csv(CLEAN_DIR / "fund_nav_clean.csv")
    bias = pd.read_csv(RES_DIR / "表1_复权因子与偏差对比.csv")
    brin_s = pd.read_csv(RES_DIR / "表5_Brinson双口径汇总与差异.csv")
    chg_mgr = pd.read_csv(RES_DIR / "表8_变更响应_F003换帅对比.csv")

    plot_fig1_nav(nav)
    plot_fig2_drawdown(nav)
    plot_fig3_brinson_waterfall(brin_s)
    plot_fig4_adj_bias(bias)
    plot_fig5_f003_manager(chg_mgr)
    print("已生成全部 5 张 300-dpi 出版级图表至：", CHART_DIR)


if __name__ == "__main__":
    main()
