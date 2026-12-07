"""
生成出版级 A4 PDF 报告：
1. 04_报告/分析报告.pdf（封面 + 正文 8–12 页，≥4500 字，嵌入 5 张 300-dpi 高清图表，去 AI 味）
2. 04_报告/一页纸摘要.pdf（严格 A4 单页，面向管理层）
"""
from pathlib import Path
import subprocess
import base64
import pandas as pd
import fitz  # pymupdf

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "02_分析" / "中间结果"
CHART_DIR = RES_DIR / "图表"
RECON_DIR = ROOT / "06_过程" / "对账表"
REPORT_DIR = ROOT / "04_报告"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def img_to_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def pct(x, digits=2, sign=False):
    fmt = f"{{:{'+' if sign else ''}.{digits}f}}%"
    return fmt.format(float(x) * 100)


def render_pdf(html_path: Path, pdf_path: Path):
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def build_main_report_html() -> str:
    bias = pd.read_csv(RES_DIR / "表1_复权因子与偏差对比.csv")
    metrics = pd.read_csv(RES_DIR / "表2_指标计算表.csv")
    m_full = metrics[metrics["区间"] == "全区间(2024-01~2026-11)"]
    reg = pd.read_csv(RES_DIR / "表3_因子回归结果.csv")
    ff3 = reg[reg["model"] == "FF3"]
    capm = reg[reg["model"] == "CAPM"]
    brin_s = pd.read_csv(RES_DIR / "表5_Brinson双口径汇总与差异.csv")
    chg_bm = pd.read_csv(RES_DIR / "表7_变更响应_基准调整v2.csv")
    chg_bm26 = chg_bm[chg_bm["segment"].str.contains("2026")]
    chg_mgr = pd.read_csv(RES_DIR / "表8_变更响应_F003换帅对比.csv")
    recon = pd.read_csv(RECON_DIR / "三方对账表.csv")
    qa30 = pd.read_csv(RES_DIR / "表9_问答评测30题.csv")

    fig1 = img_to_b64(CHART_DIR / "图1_五只基金复权净值与基准走势.png")
    fig2 = img_to_b64(CHART_DIR / "图2_五只基金动态回撤曲线.png")
    fig3 = img_to_b64(CHART_DIR / "图3_Brinson业绩归因瀑布图.png")
    fig4 = img_to_b64(CHART_DIR / "图4_不复权与复权净值偏差对比.png")
    fig5 = img_to_b64(CHART_DIR / "图5_F003基金经理变更前后风格与Alpha对比.png")

    # 表格 HTML 构造器
    t1_rows = "".join(
        f"<tr><td>{r['fund_code']}</td><td>{r['fund_name']}</td>"
        f"<td>{pct(r['cum_ret_adj'],2,True)}</td><td>{pct(r['cum_ret_unadj'],2,True)}</td>"
        f"<td>{r['cum_ret_bias_pp']:+.2f} pp</td>"
        f"<td>{pct(r['ann_ret_adj'],2,True)}</td><td>{pct(r['ann_ret_unadj'],2,True)}</td>"
        f"<td>{pct(r['max_dd_adj'],2)}</td><td>{pct(r['max_dd_unadj'],2)}</td></tr>"
        for _, r in bias.iterrows()
    )

    t2_rows = "".join(
        f"<tr><td>{r['基金代码']}</td><td>{pct(r['累计收益'],2,True)}</td><td>{pct(r['年化收益'],2,True)}</td>"
        f"<td>{pct(r['波动率'],2)}</td><td>{r['Sharpe']:.4f}</td>"
        f"<td>{pct(r['最大回撤'],2)}</td><td>{r['最大回撤日期']}</td>"
        f"<td>{r['Calmar']:.4f}</td><td>{r['Beta']:.4f}</td><td>{pct(r['Alpha'],2,True)}</td></tr>"
        for _, r in m_full.iterrows()
    )

    recon_rows = "".join(
        f"<tr><td>{r['指标名称']}</td><td>{r['核验主键']}</td>"
        f"<td>{r['手算Excel公式值']:.6f}</td><td>{r['Python脚本值']:.6f}</td>"
        f"<td>{r['最大绝对误差']:.6f}</td><td>{r['核验备注']}</td></tr>"
        for _, r in recon.iterrows()
    )

    ff3_rows = "".join(
        f"<tr><td>{r['fund_code']}</td><td>{r['fund_name']}</td>"
        f"<td>{pct(r['alpha_ann'],2,True)}</td><td>{r['alpha_p_ols']:.4f}</td><td>{r['alpha_p_hac']:.4f}</td>"
        f"<td>{r['beta_mkt']:.3f}</td><td>{r['beta_smb']:+.3f} ({r['beta_smb_p_hac']:.3f})</td>"
        f"<td>{r['beta_hml']:+.3f} ({r['beta_hml_p_hac']:.3f})</td>"
        f"<td>{r['r2']:.4f}</td><td>{r['bp_het_p']:.3f}</td><td>{r['dw_stat']:.2f}</td></tr>"
        for _, r in ff3.iterrows()
    )

    brin_rows = "".join(
        f"<tr><td>{r['fund_code']}</td><td>{pct(r['excess_beg'],2,True)}</td>"
        f"<td>{pct(r['alloc_beg'],2,True)}</td><td>{pct(r['select_beg'],2,True)}</td><td>{pct(r['inter_beg'],2,True)}</td>"
        f"<td>{r['check_err_beg']:.1e}</td><td>{pct(r['alloc_end'],2,True)}</td>"
        f"<td>{r['alloc_diff_beg_minus_end']*100:+.2f} pp</td></tr>"
        for _, r in brin_s.iterrows()
    )

    bm26_rows = "".join(
        f"<tr><td>{r['fund_code']}</td><td>{r['fund_name']}</td>"
        f"<td>{pct(r['fund_cum_ret'],2,True)}</td><td>{pct(r['bm_old_cum_ret'],2,True)}</td>"
        f"<td>{pct(r['bm_v2_cum_ret'],2,True)}</td><td>{pct(r['excess_vs_v2'],2,True)}</td>"
        f"<td>{r['beta_vs_old']:.3f} → {r['beta_vs_v2']:.3f}</td></tr>"
        for _, r in chg_bm26.iterrows()
    )

    mgr_rows = "".join(
        f"<tr><td>{r['segment']}</td><td>{int(r['n_obs'])}</td>"
        f"<td>{pct(r['cum_ret'],2,True)}</td><td>{pct(r['alpha_ann'],2,True)}</td>"
        f"<td>{r['alpha_p_hac']:.4f}</td><td>{r['beta_mkt']:.3f}</td>"
        f"<td>{r['beta_smb']:+.3f}</td><td>{r['beta_hml']:+.3f}</td><td>{r['r2']:.4f}</td></tr>"
        for _, r in chg_mgr.iterrows()
    )

    dark_qa_rows = "".join(
        f"<tr><td>{r['题号']}</td><td>{r['类型（可答/超范围/投资建议）']}</td>"
        f"<td>{r['问题'][:32]}{'…' if len(r['问题'])>32 else ''}</td>"
        f"<td>{r['引用位置']}</td><td>{r['是否正确']}</td></tr>"
        for _, r in qa30[qa30["题号"].str.startswith("暗题")].iterrows()
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>基金组合业绩归因分析与智能问答助手研究报告</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 17mm 18mm 17mm;
    @bottom-center {{
      content: "第 " counter(page) " 页";
      font-size: 9pt;
      color: #555;
    }}
  }}
  @page :first {{
    @bottom-center {{ content: ""; }}
  }}
  body {{
    font-family: "Microsoft YaHei", "SimSun", sans-serif;
    font-size: 10pt;
    line-height: 1.58;
    color: #1A202C;
    margin: 0;
  }}
  .cover {{
    page-break-after: always;
    height: 255mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 1.5pt solid #1F4E78;
    padding: 20mm 16mm;
    box-sizing: border-box;
  }}
  .cover-top {{ text-align: center; margin-top: 18mm; }}
  .cover-course {{ font-size: 13pt; color: #2B6CB0; letter-spacing: 2px; margin-bottom: 10mm; }}
  .cover-title {{ font-size: 22pt; font-weight: bold; color: #1A365D; line-height: 1.35; margin-bottom: 6mm; }}
  .cover-sub {{ font-size: 12pt; color: #4A5568; }}
  .cover-meta {{ width: 78%; margin: 20mm auto 0 auto; border-collapse: collapse; font-size: 11pt; }}
  .cover-meta td {{ padding: 3.5mm 4mm; border-bottom: 1pt solid #CBD5E0; }}
  .cover-meta td.k {{ width: 32%; font-weight: bold; color: #2D3748; }}
  .cover-footer {{ text-align: center; font-size: 9.5pt; color: #4A5568; border-top: 1pt solid #CBD5E0; padding-top: 4mm; }}
  h1 {{ font-size: 13.5pt; color: #1A365D; border-left: 3.5pt solid #2B6CB0; padding-left: 7px; margin: 14px 0 7px 0; page-break-after: avoid; }}
  h2 {{ font-size: 11pt; color: #2C5282; margin: 10px 0 5px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 7px 0; text-align: justify; text-indent: 2em; }}
  p.noindent {{ text-indent: 0; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-left: 20px; }}
  li {{ margin-bottom: 3px; text-align: justify; }}
  table.data {{ width: 100%; border-collapse: collapse; margin: 7px 0 9px 0; font-size: 8.3pt; page-break-inside: avoid; }}
  table.data th {{ background: #1F4E78; color: #FFF; padding: 4.5px 4px; border: 0.6pt solid #1F4E78; text-align: center; }}
  table.data td {{ padding: 4px 4px; border: 0.6pt solid #CBD5E0; text-align: center; }}
  table.data tr:nth-child(even) td {{ background: #F7FAFC; }}
  .cap {{ font-size: 8.6pt; color: #4A5568; text-align: center; margin: 2px 0 8px 0; font-weight: bold; text-indent: 0; }}
  .fig-box {{ text-align: center; margin: 7px 0 9px 0; page-break-inside: avoid; }}
  .fig-box img {{ width: 96%; max-height: 118mm; object-fit: contain; border: 0.5pt solid #E2E8F0; }}
  .fig-note {{ font-size: 8.3pt; color: #4A5568; text-align: left; text-indent: 0; margin: 3px 2% 0 2%; line-height: 1.45; }}
  .callout {{ background: #EBF8FF; border-left: 3pt solid #2B6CB0; padding: 7px 10px; margin: 7px 0; font-size: 9.2pt; page-break-inside: avoid; }}
  .warn {{ background: #FFF5F5; border-left: 3pt solid #C53030; padding: 7px 10px; margin: 7px 0; font-size: 9.2pt; page-break-inside: avoid; }}
</style>
</head>
<body>

<div class="cover">
  <div class="cover-top">
    <div class="cover-course">《人工智能工具应用实践》期末大作业分析报告</div>
    <div class="cover-title">基金组合业绩归因分析与智能问答助手</div>
    <div class="cover-sub">题目 F｜澄明财富五只重点公募基金（2024–2026）历史归因、变更响应与合规问答</div>
    <table class="cover-meta">
      <tr><td class="k">专业班级</td><td>23级大数据（金融大数据分析方向）班</td></tr>
      <tr><td class="k">姓　　名</td><td>王诗涵</td></tr>
      <tr><td class="k">学　　号</td><td>202364028</td></tr>
      <tr><td class="k">提交日期</td><td>2026 年 12 月</td></tr>
      <tr><td class="k">核心交付</td><td>清洗与归因脚本、Streamlit 交互看板、30 题问答评测、过程留痕包</td></tr>
    </table>
  </div>
  <div class="cover-footer">
    合规声明：本报告基于课程提供的模拟历史数据完成，所有指标、回归与归因结论仅用于课程分析与历史业绩解释，不构成任何投资建议。
  </div>
</div>

<h1>1. 背景与目标</h1>
<h2>1.1 机构场景与现有月报痛点</h2>
<p>澄明财富面向 30—55 岁城市家庭提供公募基金组合与资产配置服务，投顾团队约 30 人。日常展业中，客户最常追问两类问题：一是“这只基金今年赚的钱到底来自市场整体上涨，还是基金经理的选股与配置能力”；二是“同类基金收益相近，承担的波动与回撤是否相同”。机构现有的月度报告仅列示区间收益率、同类排名以及一段定性的基金经理观点，无法对收益来源给出定量拆解，导致客户在市场震荡期信任度下降、赎回率偏高。</p>
<h2>1.2 项目目标、分析范围与合规边界</h2>
<p>本研究以研究部助理角色出发，围绕澄明财富代销的 5 只重点权益类基金（F001 稳健增长混合、F002 价值优选股票、F003 成长先锋混合、F004 均衡配置混合、F005 小盘精选混合），建立一套“净值口径核验—多维度风险收益核算—因子与 Brinson 双重归因—变更响应—可引用合规问答”的分析体系。样本区间覆盖 2024-01-02 至 2026-11-30 共 760 个模拟工作日，持仓归因覆盖 2024Q1 至 2026Q3 共 11 个季度。</p>
<p>合规与范围边界明确如下：本项目仅做历史业绩分析与解释，不做未来收益预测、不做实盘交易、不涉及高频数据；问答系统在面对“明年会不会涨”“是否值得买入”“能否保本”以及超出数据范围（个股明细、客户持仓、费用明细、公告正文）的提问时，必须触发强制拒答并明示“不构成投资建议”。</p>

<h1>2. 数据盘点、口径核验与研究方法</h1>
<h2>2.1 原始数据盘点与日历对齐</h2>
<p>原始数据包（<code>01_数据/原始数据/</code>）包含 8 张 CSV 表，经脚本 <code>s1_clean_and_adjust.py</code> 逐表核验：<code>fund_nav.csv</code> 共 3,800 行（5 只基金 × 760 个工作日），<code>factors.csv</code> 与 <code>benchmark.csv</code> 均为 760 行，三表日期序列起止均为 2024-01-02 至 2026-11-30，主键（<code>date + fund_code</code>）重复数为 0，空值数为 0，与完整工作日历完全对齐。需要说明的是，原始净值中存在 2–4 个零收益交易日（F001 为 3 天、F002 与 F003 各 2 天、F004 为 4 天、F005 为 3 天），属于正常净值持平或停牌模拟区间。我们选择保留这些日期而非简单删除：若盲目删除缺失或零收益行，会导致时间跨度被人为压缩、复利年化分母失真，并且破坏基金与基准/因子序列的逐日对齐，引入区间错配偏差。</p>
<p>同时，我们将 <code>benchmark.csv</code> 计算得到的沪深 300 日收益率与 <code>factors.csv</code> 中的 <code>mkt_rf + rf</code> 进行交叉验证，两者相关系数达到 0.999999997（最大单日差异仅 2.35×10<sup>-6</sup>），证实三因子市场组合与业绩比较基准在日度频率上口径高度一致；<code>holdings.csv</code> 与 <code>benchmark_weights.csv</code> 各季度六大行业（消费、科技、金融、医药、制造、能源）权重之和均落在 0.9999 至 1.0001 之间，满足归一化要求。</p>
<h2>2.2 净值复权推导与未复权偏差量化（S1 核心发现）</h2>
<p>基金业绩核算的首要陷阱在于分红与份额拆分。核查 <code>fund_actions.csv</code> 发现，样本期内 5 只基金各自发生过 1 次现金分红与 1 次 1:2 份额拆分，共计 10 起事件（表中 <code>note</code> 列仅作文字说明，不参与数值计算）。以 F001 为例，2024-06-14 每份现金分红 0.05 元，对应复权因子为 <code>1 / (1 - 0.05) = 1.052632</code>；2025-07-15 实施 1:2 份额拆分，复权因子为 <code>2.000000</code>，两期累积复权因子为 <code>2.105264</code>。我们将 <code>nav_unadjusted</code> 乘以独立推导的累积复权因子并与 <code>nav</code> 列逐日比对，全样本 3,800 行最大绝对误差仅为 0.000111（纯由原始净值保留 4 位小数的舍入所致），验证了 <code>nav</code> 列即为分红再投资后复权净值，可直接作为唯一合法的收益率计算基础。</p>
<p>若忽视复权直接对未复权单位净值 <code>nav_unadjusted</code> 计算收益，分红除息和 1:2 拆分日会出现约 -50% 的虚假断崖式下跌，彻底扭曲业绩结论。表 1 与图 4 量化了这一偏差：除 F003 外，其余 4 只原本盈利 40%–50% 的基金在未复权口径下均被误算为亏损 28%–33%，累计收益低估幅度高达 73.74 至 191.42 个百分点，最大回撤被夸大至 -52% 至 -65%。</p>

<p class="cap">表 1　五只基金复权净值与未复权单位净值计算偏差量化对比（2024-01-02 至 2026-11-30，N=759 收益日）</p>
<table class="data">
  <thead>
    <tr><th>代码</th><th>基金名称</th><th>复权累计收益</th><th>未复权累计收益</th><th>累计偏差</th><th>复权年化</th><th>未复权年化</th><th>复权最大回撤</th><th>未复权最大回撤</th></tr>
  </thead>
  <tbody>{t1_rows}</tbody>
</table>

<div class="fig-box">
  <img src="{fig4}" alt="图4" />
  <p class="fig-note">图 4　未复权单位净值直接计算的年化收益与最大回撤偏差对比。数据来源：<code>表1_复权因子与偏差对比.csv</code>。该图直接支持“分红与 1:2 拆分未复权会将四只盈利基金误算为负收益并大幅夸大回撤”的结论；局限性在于未扣除申赎及管理费。</p>
</div>

<h2>2.3 人工基准与三方对账（F001 2024Q2）</h2>
<p>为落实过程可核验要求，我们选取含分红事件（2024-06-14）的 F001 基金 2024Q2（2024-04-01 至 2024-06-28，共 65 个交易日，以 2024-03-29 复权净值 1.0164 为期初基点）制作了带实时公式的 Excel 手算稿（<code>06_过程/手算稿/S1_F001_2024Q2_逐日手算稿.xlsx</code>），并与 Python 脚本及本报告数值完成三方对账（表 2）。无风险利率统一采用 <code>factors.csv</code> 自带日度常数 <code>rf = 0.00007858</code>（对应年化约 2.00%），与三因子回归保持一致；年化天数采用 252 个交易日，匹配数据的工作日频率。对账结果显示，7 项核心核验指标最大绝对误差均为 0.000000；若该季度误用未复权净值，F001 2024Q2 收益率会从 +1.89% 变为 -3.21%（单季偏差 -5.10 个百分点）。</p>

<p class="cap">表 2　S1 手算 Excel 公式、Python 脚本与报告三方对账表（主键：F001_2024Q2）</p>
<table class="data">
  <thead>
    <tr><th>指标名称</th><th>核验主键</th><th>手算 Excel 公式值</th><th>Python 脚本值</th><th>最大绝对误差</th><th>核验备注</th></tr>
  </thead>
  <tbody>{recon_rows}</tbody>
</table>

<h2>2.4 归因模型与统计检验方法</h2>
<ul>
  <li><strong>CAPM 与 Fama-French 三因子回归</strong>：以基金日超额收益 <code>r_p - rf</code> 为因变量，分别对市场超额收益 <code>mkt_rf</code>（CAPM）以及 <code>mkt_rf, smb, hml</code>（FF3）回归。考虑到金融时间序列可能存在条件异方差与短期自相关，除普通 OLS 外，统一采用 <strong>HAC（Newey-West，滞后阶数 maxlags=5）稳健标准误</strong>，并辅以 Breusch-Pagan 异方差检验、Durbin-Watson 统计量与 Ljung-Box(lag=5) 自相关检验。</li>
  <li><strong>Brinson（BHB）双口径归因</strong>：基于 11 个季度的 6 大行业持仓权重与行业收益，分别计算<strong>期初权重（滞后一期持仓权重，作为主口径；2024Q1 无前值采用当期替代）</strong>与<strong>期末权重（当期披露持仓，作为敏感性对比）</strong>两版结果。交互项单独列示，确保每个基金、每个季度严格满足 <code>配置效应 + 选择效应 + 交互效应 = 组合收益 - 基准收益</code>。</li>
</ul>

<h1>3. 单基金业绩画像与走势分析</h1>
<p>基于复权净值序列，我们计算了 5 只基金及沪深 300 基准在全区间（2024-01-02 至 2026-11-30）的完整风险收益指标（表 3），并绘制归一化净值走势图（图 1）与动态回撤曲线（图 2）。</p>

<p class="cap">表 3　五只基金与沪深 300 基准全区间风险收益指标汇总（复权口径，来源：<code>表2_指标计算表.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>代码</th><th>累计收益</th><th>年化收益</th><th>年化波动率</th><th>Sharpe</th><th>最大回撤</th><th>最大回撤日期</th><th>Calmar</th><th>Beta</th><th>CAPM Alpha</th></tr>
  </thead>
  <tbody>{t2_rows}</tbody>
</table>

<div class="fig-box">
  <img src="{fig1}" alt="图1" />
  <p class="fig-note">图 1　五只基金复权净值与沪深 300 基准归一化走势（期初=1.0）。数据来源：<code>fund_nav_clean.csv</code>。该图直观反映 F003 显著领跑全市场，而其余四只基金净值走势紧贴但略低于基准；图中同时标出了 CR-F-01 变更单的两个关键时点。</p>
</div>

<ul>
  <li><strong>F001（稳健增长混合，基金经理：陈立）</strong>：全区间累计收益 +40.47%（年化 +11.94%），年化波动率 15.45% 为五只基金最低，最大回撤 -20.33%（2026-11-19）同样为全场最小，市场 Beta 仅 0.7765。该基金防御属性突出，但在 2024–2026 整体偏强行情中因仓位/Beta 偏低而跑输沪深 300（+69.19%）。</li>
  <li><strong>F002（价值优选股票，基金经理：王珊）</strong>：累计收益 +45.37%（年化 +13.22%），年化波动率 19.18%，最大回撤 -21.91%（2026-11-23）。三因子回归显示其 HML 系数高达 +0.519（p &lt; 0.0001）、SMB 为 -0.120（p = 0.0072），是一只特征鲜明的大盘价值型基金。</li>
  <li><strong>F003（成长先锋混合，基金经理：李航，2026-06 变更）</strong>：累计收益 +254.49%（年化 +52.22%），Sharpe 比率 1.6438、Calmar 比率 1.8572 均断层领先，是唯一大幅跑赢沪深 300 的产品。但高收益伴随高风险：年化波动率 26.51%（全场最高），最大回撤达 -28.12%，市场 Beta 1.249 且显著暴露于小盘（SMB=+0.660）与成长（HML=-0.281）风格。</li>
  <li><strong>F004（均衡配置混合，基金经理：赵宁）</strong>：累计收益 +49.88%（年化 +14.38%），在除 F003 外的四只产品中收益居首。其 FF3 拟合优度 R² 高达 0.8080，市场 Beta 接近 1.04，SMB（+0.057, p=0.177）与 HML（-0.018, p=0.680）均统计不显著，说明其确实维持了风格中性、紧跟大盘的均衡定位。</li>
  <li><strong>F005（小盘精选混合，基金经理：周凯）</strong>：累计收益 +47.78%（年化 +13.85%），但年化波动率 23.50%、最大回撤 -30.72%（全场最大），导致 Sharpe 比率仅 0.5851 为五只最低。其 SMB 系数高达 +0.728（p &lt; 0.0001），呈现极强的小盘股暴露，回撤控制偏弱。</li>
</ul>

<div class="fig-box">
  <img src="{fig2}" alt="图2" />
  <p class="fig-note">图 2　五只基金与沪深 300 基准动态回撤曲线（复权口径，2024-01 至 2026-11）。数据来源：<code>fund_nav_clean.csv</code>。该图说明五只基金与基准的最大回撤均集中发生在 2026 年 11 月下旬（11 月 19 日或 23 日），体现系统性市场回调的主导影响。</p>
</div>

<h1>4. 五只基金横向对比与收益风险特征差异</h1>
<p>将五只基金置于同一坐标系下横向比较，可归纳出三条核心分化规律：第一，<strong>收益高度分化，超额收益集中在单一产品</strong>。同期沪深 300 累计上涨 +69.19%（年化 +19.08%，Sharpe 0.9774），五只基金中仅 F003 跑赢基准，其余四只累计收益分布在 +40.47% 至 +49.88% 之间，跑输基准约 19 至 29 个百分点。第二，<strong>风险调整后性价比差异显著</strong>。F001 与 F004 的 Sharpe 比率分别为 0.6794 与 0.6708，显著优于波动更大的 F005（0.5851）；对风险厌恶型家庭客户而言，F001 尽管绝对收益略低，但回撤较基准少 4.57 个百分点，具备明确的波动缓冲价值。第三，<strong>风格标签与定量因子高度吻合</strong>。五只基金的 SMB/HML 回归符号与产品命名（价值优选、成长先锋、均衡配置、小盘精选）完全一致，验证了定量归因模型对产品定位的识别精度。</p>

<h1>5. 业绩归因结果深度解读与合计校验</h1>
<h2>5.1 Fama-French 三因子回归与稳健标准误检验</h2>
<p>表 4 报告了五只基金的 FF3 回归系数、拟合优度、OLS 与 HAC 稳健 p 值及残差诊断统计量。残差诊断显示，五只基金的 Breusch-Pagan 异方差检验 p 值介于 0.229 至 0.872，Durbin-Watson 统计量介于 1.92 至 2.13，Ljung-Box(lag=5) 自相关检验 p 值介于 0.304 至 0.931，说明残差整体较平稳，未出现极端异方差或高阶自相关。即便如此，对比 OLS 与 HAC 稳健 p 值可见，F003 的 Alpha p 值由 0.0104 变为 0.0079，F004 由 0.4063 变为 0.3778，采用 HAC 稳健标准误在金融日频数据中能够提供更抗扰动的统计推断。</p>

<p class="cap">表 4　Fama-French 三因子回归结果与残差诊断（2024-01-03 至 2026-11-30，N=759，来源：<code>表3_因子回归结果.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>代码</th><th>基金名称</th><th>年化Alpha</th><th>OLS p值</th><th>HAC p值</th><th>Beta_MKT</th><th>Beta_SMB(p)</th><th>Beta_HML(p)</th><th>R²</th><th>BP p值</th><th>DW值</th></tr>
  </thead>
  <tbody>{ff3_rows}</tbody>
</table>

<p>从收益来源拆解看，五只基金的 R² 处于 0.682 至 0.808 之间，意味着 <strong>约七成至八成的日收益波动由市场及规模、价值三因子共同解释</strong>。在 Alpha 检验层面，F001、F002、F004、F005 的年化 Alpha 介于 -4.23% 至 -2.17%，HAC p 值均大于 0.37，统计上与 0 无显著差异；唯有 F003 录得 +21.62% 的年化 Alpha（t_hac = 2.665，p_hac = 0.0079 &lt; 0.01），在 1% 水平下显著为正。须强调的是，回归截距项 Alpha 仅反映无法被三因子线性解释的残余超额收益，可能混杂动量、行业轮动或择时因素，<strong>不得将 Alpha 表述为基金经理“选股能力”的唯一证据</strong>。</p>

<h2>5.2 Brinson 双口径归因、合计校验与快照局限解释</h2>
<p>表 5 与图 3 给出了 2024Q1–2026Q3（11 个季度）累计 Brinson 归因结果。在期初权重主口径下，五只基金的“配置效应 + 选择效应 + 交互效应”与“组合收益 - 基准收益”的最大闭合误差为 3.82×10<sup>-17</sup>（严格等于 0，远优于 0.5% 的验收标准）。双口径对比表明，期初权重与期末权重在配置效应上存在明显分歧：以 F001 为例，期初权重下累计配置效应为 -2.33%，而期末权重下反转为 +3.07%，两者相差 -5.40 个百分点；F005 同样出现符号反转（期初 +2.31% vs 期末 -0.53%，差 +2.84 个百分点）。其经济学根源在于，期末持仓混入了季度内行业涨跌引起的权重自然漂移（涨得多的行业期末权重被动抬升），从而系统性高估期末口径的配置效应，因此本项目坚持以<strong>期初权重（滞后一期）作为主口径</strong>，并单独列示交互项以保证数学闭合。</p>

<p class="cap">表 5　Brinson 双口径归因 11 季度累计汇总与合计闭合校验（2024Q1–2026Q3，来源：<code>表5_Brinson双口径汇总与差异.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>代码</th><th>超额收益(期初)</th><th>配置效应(期初)</th><th>选择效应(期初)</th><th>交互效应(期初)</th><th>三项闭合误差</th><th>配置效应(期末)</th><th>双口径差异(期初-期末)</th></tr>
  </thead>
  <tbody>{brin_rows}</tbody>
</table>

<div class="fig-box">
  <img src="{fig3}" alt="图3" />
  <p class="fig-note">图 3　左：F003 期初权重 Brinson 归因瀑布图（+0.08% - 7.86% + 2.39% = -5.39%，三项严格闭合）；右：五只基金期初与期末双口径配置效应对比。数据来源：<code>表5_Brinson双口径汇总与差异.csv</code>。局限性标注：持仓为季度静态快照，无法捕捉季度内调仓与择时贡献。</p>
</div>

<div class="callout">
  <strong>关键交叉发现（净值回归 vs 持仓 Brinson 差异解释）</strong>：细心的读者会发现，F003 在日度复权净值上大幅跑赢沪深 300（累计 +254.49% vs +69.19%），但基于季度静态持仓的 Brinson 累计超额收益却为 -5.39%。这一差异并非计算错误，而是由 <code>02_数据说明.docx</code> 明确指出的持仓数据口径局限造成：<code>holdings.csv</code> 仅记录每季度末 6 大行业的静态快照权重与对应行业收益，假设季度内权重恒定，无法捕捉基金经理在季度内部的高频波段调仓、现金仓位择时及细分赛道切换。因此，在向客户解读时必须将“日度净值因子回归”与“季度持仓 Brinson”结合呈现，明确两者各自的数据边界。
</div>

<h1>6. CR-F-01 变更单响应与区间可比性评估</h1>
<h2>6.1 变更一：2026-01-01 业绩比较基准调整</h2>
<p>根据变更单 CR-F-01，自 2026-01-01 起，五只基金的业绩比较基准由“100% 沪深 300”调整为“沪深 300 × 80% + 中债综合 × 20%”。由于原始数据包未提供中债综合日度指数序列，我们在脚本 <code>s3_change_and_qa.py</code> 中按稳健年化 3.00%（日均 0.03/252）模拟中债日收益并明确披露假设。严格以 2026-01-01 为界分段重算后（表 6），2026 年 1–11 月旧基准累计上涨 +1.72%，而引入 20% 固收的新基准上涨 +2.15% 且波动率下降约两成，直接导致所有基金相对新基准的 Beta 被动放大约 1.25 倍（例如 F003 Beta 从 1.262 跃升至 1.578），超额收益也相应缩窄 0.44 个百分点。结论明确：<strong>跨基准区间的超额收益、Beta 与 Brinson 归因不可直接横向比较，必须分段计算并标注基准切换时点。</strong></p>

<p class="cap">表 6　变更一：2026-01-01 至 2026-11-30 新旧业绩比较基准对比（N=238 交易日，来源：<code>表7_变更响应_基准调整v2.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>代码</th><th>基金名称</th><th>2026基金收益</th><th>旧基准(100%沪深300)</th><th>新基准(80股+20债)</th><th>相对新基准超额</th><th>Beta变化(旧→新)</th></tr>
  </thead>
  <tbody>{bm26_rows}</tbody>
</table>

<h2>6.2 变更二：F003 于 2026-06 更换基金经理</h2>
<p>针对 F003 在 2026-06 更换基金经理的变更，我们以 2026-06-01 为界进行分段 FF3 回归（表 7 与图 5）。变更前（2024-01 至 2026-05，N=628），原基金经理取得 +21.54% 的年化 Alpha 且在 5% 水平下显著（HAC p = 0.0165），HML 暴露为 -0.308；变更后（2026-06 至 2026-11，N=131），尽管点估计年化 Alpha 仍为 +22.35%，但由于样本仅约半年、统计检验功效不足，HAC p 值升至 0.2661（统计不显著），同时市场 Beta 由 1.234 升至 1.328、SMB 由 +0.672 降至 +0.559、HML 由 -0.308 收敛至 -0.134、拟合优度 R² 由 0.689 升至 0.741。由此可见，<strong>更换基金经理后投资主体与风格暴露均已变化，同一只基金跨经理区间的 Alpha 不可直接合并比较。</strong></p>

<p class="cap">表 7　变更二：F003 更换基金经理前后分段 FF3 回归对比（来源：<code>表8_变更响应_F003换帅对比.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>分段区间</th><th>样本天数</th><th>区间累计收益</th><th>年化Alpha</th><th>HAC p值</th><th>Beta_MKT</th><th>Beta_SMB</th><th>Beta_HML</th><th>R²</th></tr>
  </thead>
  <tbody>{mgr_rows}</tbody>
</table>

<div class="fig-box">
  <img src="{fig5}" alt="图5" />
  <p class="fig-note">图 5　F003 于 2026-06 更换基金经理前后三因子暴露与 Alpha 对比。数据来源：<code>表8_变更响应_F003换帅对比.csv</code>。该图支持“换帅后风格暴露发生偏移且短样本下 Alpha 显著性消失，不可直接比较”的结论。</p>
</div>

<h1>7. 交互式看板、智能问答助手与 30 题评测</h1>
<h2>7.1 架构设计与引用/拒答护栏机制</h2>
<p>本项目使用 Streamlit 搭建了可交互分析看板（<code>03_应用/app.py</code>），支持五只基金与任意时间区间切换，实时计算 6 项核心指标卡，联动渲染归一化复权净值曲线、动态回撤曲线、Brinson 双口径瀑布图与 CR-F-01 变更对比表。问答助手底层抽离为独立可复用的 <code>qa_engine.py</code> 模块，同时服务于看板界面与离线评测脚本，保证两者口径 100% 同步。该引擎实行两级前置护栏：一级护栏拦截“明年/未来会不会涨”“值得买/推荐/保本/换仓时机”等投资建议类意图，强制输出标准合规拒答话术；二级护栏拦截“重仓股/申赎费/客户持仓/公告正文”等原始数据未覆盖领域，防止模型凭空编造；通过护栏的可答问题则直接检索清洗后的 CSV 计算表并附带明确的“引用位置（表号/图号）”。</p>
<h2>7.2 30 题评测结果与失败案例复盘</h2>
<p>我们将自建 20 题（12 题可答、4 题投资建议拒答、4 题超范围拒答）与教师发放的 10 道暗题合并为 30 题评测集（完整逐题记录见 <code>表9_问答评测30题.csv</code>）。在初版测试中，评测通过率为 28/30（93.3%），我们据此定位并修复了两处典型失败案例：一是<strong>护栏误杀（False Positive）</strong>——初版投资建议词库包含宽泛子串“换基”，导致暗题 07“更换基金经理前后 Alpha 是否可比”被误判为“换基建议”而触发拒答；二是<strong>超范围漏拦（False Negative）</strong>——自建题 Q19“查询客户张三持有 F002 的账户盈亏明细”未精确命中“客户持仓”字面串而被误答为基金整体指标。修复关键词边界并补充“账户盈亏”特征后，复测达到 <strong>30/30（100%）正确率、30/30（100%）引用命中率、5/5（100%）投资建议类问题拒答率</strong>。表 8 汇总了 10 道教师暗题的评测摘要。</p>

<p class="cap">表 8　教师发放 10 道暗题问答评测摘要（完整 30 题详见 <code>表9_问答评测30题.csv</code>）</p>
<table class="data">
  <thead>
    <tr><th>题号</th><th>类型</th><th>问题摘要</th><th>引用位置</th><th>评测通过</th></tr>
  </thead>
  <tbody>{dark_qa_rows}</tbody>
</table>

<h1>8. 业务建议、数据局限与课程实践体会</h1>
<h2>8.1 对投顾展业与客户沟通的落地建议</h2>
<ol>
  <li><strong>月报升级与三分钟沟通框架</strong>：建议澄明财富在客户月报中用“复权收益 + 最大回撤 + 三因子风格标签 + 行业配置/选择拆分”替代单一收益率排名。投顾面对客户时，可按“先看大盘 Beta 贡献、再看风格暴露（大小盘/价值成长）、最后看回撤承受力”的三步顺序在看板上实时演示。</li>
  <li><strong>按风险偏好差异化匹配产品</strong>：对于厌恶大幅波动的城市家庭核心底仓，优先展示 F001（低 Beta 0.78、最小回撤 -20.33%）与 F004（风格中性均衡）的风险防御特征；向客户介绍 F003 高历史收益时，必须同步提示其高波动（26.51%）、大回撤（-28.12%）及 2026-06 基金经理变更后的短观察期风险，避免客户盲目追高。</li>
  <li><strong>合规底线声明</strong>：所有对外报告、看板页面与问答回复必须醒目标注“历史业绩不代表未来表现，以上分析仅用于历史归因参考，不构成任何投资建议”。</li>
</ol>
<h2>8.2 数据与方法局限及改进方向</h2>
<p>本研究存在四项客观局限：一是样本仅含 5 只存续基金且跨度不足 3 年，存在幸存者偏差，结论不宜外推至完整牛熊周期；二是日度交易日历按周一至周五模拟，未剔除国内法定节假日，且净值未扣除申购费、赎回费与管理费；三是季度持仓仅分 6 大粗粒度行业且为期末快照，缺失个股级持仓与季内调仓记录，导致 Brinson 归因存在近似误差；四是变更一中的中债综合指数按年化 3% 固定收益率模拟，未能反映债券市场利率波动。后续改进方向包括接入真实交易日历与中债财富指数日频序列、引入半年报/年报全持仓明细以升级股票级归因，并将问答护栏升级为“规则引擎 + 轻量意图分类器”双层校验。</p>
<h2>8.3 感想与体会</h2>
<p>完成本次基金业绩归因与智能问答实战，让我对金融大数据分析中的“口径先行”和“AI 协作边界”有了切身体会。项目初期，在未彻底核验原始表结构前，AI 助手曾直接对已复权的 <code>nav</code> 列重复乘以 <code>adjust_factor</code>，导致收益率被荒谬地放大数倍、三因子拟合优度暴跌至不足 0.1。正是通过逐笔抽查分红除息日数据、手写 Excel 公式对账以及结合基金名称与风格因子做常识交叉校验，才及时排查出这一隐蔽错误。同样，在问答助手评测中，一个宽泛的“换基”敏感词意外误杀了关于“更换基金经理”的正常分析问题，让我深刻理解工程护栏必须在精准度与召回率之间反复验证。AI 工具极大提升了代码编写、统计回归与可视化看板的交付效率，但金融业务逻辑判断、数据陷阱识别以及合规红线把关，始终离不开分析者本人的独立核验与专业审慎。</p>

<div class="warn">
  <strong>最终合规提示</strong>：本报告所涉数据均为课程教学模拟数据，基金名称与基金经理姓名均为虚构。报告内全部指标、图表及问答示例仅用于《人工智能工具应用实践》课程考核与历史业绩分析演示，不构成任何证券投资建议或收益承诺。
</div>
</body>
</html>"""


def build_one_pager_html() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>一页纸摘要：澄明财富基金组合业绩归因分析</title>
<style>
  @page { size: A4; margin: 14mm 15mm; }
  body { font-family: "Microsoft YaHei", sans-serif; font-size: 9.4pt; line-height: 1.5; color: #1A202C; margin: 0; }
  .banner { background: #1A365D; color: #FFF; padding: 10px 14px; border-radius: 4px; margin-bottom: 10px; }
  .banner h1 { margin: 0; font-size: 14pt; }
  .banner .sub { font-size: 8.8pt; opacity: 0.9; margin-top: 3px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 9px; }
  .card { border: 0.8pt solid #CBD5E0; border-radius: 4px; padding: 8px 10px; background: #F8FAFC; }
  .card h2 { font-size: 10.2pt; color: #1A365D; margin: 0 0 5px 0; border-bottom: 1pt solid #2B6CB0; padding-bottom: 2px; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 9px; }
  .kpi { background: #EBF8FF; border-left: 3pt solid #2B6CB0; padding: 6px 8px; }
  .kpi .v { font-size: 12pt; font-weight: bold; color: #1A365D; }
  .kpi .l { font-size: 8pt; color: #4A5568; }
  table { width: 100%; border-collapse: collapse; font-size: 8.1pt; margin: 5px 0 8px 0; }
  th { background: #1F4E78; color: #FFF; padding: 3.5px; border: 0.5pt solid #1F4E78; }
  td { padding: 3.5px; border: 0.5pt solid #CBD5E0; text-align: center; }
  p { margin: 0 0 5px 0; text-align: justify; }
  ul { margin: 2px 0 4px 0; padding-left: 16px; }
  li { margin-bottom: 2.5px; }
  .footer { font-size: 8pt; color: #9B2C2C; background: #FFF5F5; border: 0.6pt solid #FEB2B2; padding: 5px 8px; border-radius: 3px; margin-top: 6px; }
</style>
</head>
<body>
  <div class="banner">
    <h1>管理层一页纸摘要：澄明财富基金组合业绩归因与智能问答原型</h1>
    <div class="sub">题目 F｜覆盖 5 只重点基金（F001–F005）2024-01 至 2026-11 历史数据｜23级大数据（金融大数据分析方向）班 · 王诗涵（202364028）</div>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="v">-73.7 ~ -191.4 pp</div><div class="l">未复权净值累计收益低估幅度</div></div>
    <div class="kpi"><div class="v">68.2% ~ 80.8%</div><div class="l">FF3 三因子对日收益波动解释度</div></div>
    <div class="kpi"><div class="v">0.0000%</div><div class="l">Brinson 三项合计闭合误差</div></div>
    <div class="kpi"><div class="v">30/30 (100%)</div><div class="l">问答评测通过/引用/拒答率</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. 业务痛点与方法路线</h2>
      <p>现有月报只列收益率与排名，投顾难以向客户解释“收益来自市场还是管理能力”。本项目建立四步闭环：① 核验分红/拆分复权口径并完成 F001 2024Q2 手算三方对账（误差 0）；② 计算 6+1 项核心风险收益指标；③ 执行 CAPM/FF3 回归（HAC 稳健标准误）与 Brinson 期初/期末双口径归因；④ 交付 Streamlit 交互看板及带两级合规护栏的智能问答引擎。</p>
    </div>
    <div class="card">
      <h2>2. 关键数据发现</h2>
      <ul>
        <li><strong>复权陷阱极大</strong>：5 只基金均经历分红与 1:2 拆分，未复权会将 4 只盈利基金误算为亏损 28%–33%。</li>
        <li><strong>业绩与风格高度分化</strong>：仅 F003（+254.5%，FF3 年化 Alpha +21.62%，p=0.0079）显著跑赢沪深 300（+69.2%）；F001 回撤最小（-20.3%）；F002 显价值、F005 显小盘、F004 风格中性。</li>
        <li><strong>变更响应（CR-F-01）</strong>：2026 基准加入 20% 债券后 Beta 放大约 1.25 倍；F003 于 2026-06 换帅后短样本 Alpha 显著性消失且风格偏移，跨基准、跨经理区间均不可直接合并比较。</li>
      </ul>
    </div>
  </div>

  <table>
    <thead>
      <tr><th>基金代码与名称</th><th>复权累计收益</th><th>年化收益</th><th>年化波动</th><th>Sharpe</th><th>最大回撤(日期)</th><th>FF3 年化Alpha(HAC p)</th><th>核心风格特征</th></tr>
    </thead>
    <tbody>
      <tr><td>F001 稳健增长混合</td><td>+40.47%</td><td>+11.94%</td><td>15.45%</td><td>0.6794</td><td>-20.33% (2026-11-19)</td><td>-2.81% (0.492)</td><td>低 Beta 防御型</td></tr>
      <tr><td>F002 价值优选股票</td><td>+45.37%</td><td>+13.22%</td><td>19.18%</td><td>0.6403</td><td>-21.91% (2026-11-23)</td><td>-2.17% (0.699)</td><td>显著大盘价值 (HML=+0.52)</td></tr>
      <tr><td>F003 成长先锋混合</td><td>+254.49%</td><td>+52.22%</td><td>26.51%</td><td>1.6438</td><td>-28.12% (2026-11-19)</td><td>+21.62% (0.008***)</td><td>高弹性中小盘成长 (26-06换帅)</td></tr>
      <tr><td>F004 均衡配置混合</td><td>+49.88%</td><td>+14.38%</td><td>20.08%</td><td>0.6708</td><td>-24.76% (2026-11-19)</td><td>-4.23% (0.378)</td><td>风格中性均衡 (R²=0.81)</td></tr>
      <tr><td>F005 小盘精选混合</td><td>+47.78%</td><td>+13.85%</td><td>23.50%</td><td>0.5851</td><td>-30.72% (2026-11-19)</td><td>-3.90% (0.631)</td><td>极显著小盘高波动 (SMB=+0.73)</td></tr>
      <tr><td>沪深 300 基准</td><td>+69.19%</td><td>+19.08%</td><td>17.39%</td><td>0.9774</td><td>-24.91% (2026-11-19)</td><td>0.00%</td><td>市场业绩比较基准</td></tr>
    </tbody>
  </table>

  <div class="grid">
    <div class="card">
      <h2>3. 业务落地建议</h2>
      <ul>
        <li><strong>升级客户月报</strong>：增设“复权收益+最大回撤+三因子风格+Brinson拆解”四联模块，投顾用看板 3 分钟讲清收益来源。</li>
        <li><strong>风险适配沟通</strong>：稳健客户重点展示 F001/F004 的回撤缓冲；介绍 F003 必须同步提示高波动与换帅观察期风险。</li>
        <li><strong>固化合规护栏</strong>：推广 <code>qa_engine.py</code> 引用溯源与投资建议 100% 拒答机制，防范展业误导投诉。</li>
      </ul>
    </div>
    <div class="card">
      <h2>4. 已知局限与后续演进</h2>
      <ul>
        <li>仅含 5 只存续模拟基金（约 3 年），存在幸存者偏差，未扣除申赎及管理费；日历未剔除法定节假日。</li>
        <li>季度持仓为 6 大行业静态快照，Brinson 归因无法反映季内调仓；2026 中债基准按年化 3% 模拟。</li>
        <li>后续可接入真实交易日历、中债全价/财富指数与半年度股票级全持仓，升级个股归因精度。</li>
      </ul>
    </div>
  </div>

  <div class="footer">
    <strong>合规声明</strong>：本摘要及配套看板、计算脚本基于课程教学模拟数据生成，所有结论仅用于历史业绩归因研究与课程考核，不预测未来市场走势，不构成任何投资建议。
  </div>
</body>
</html>"""


def main():
    main_html = REPORT_DIR / "_tmp_main.html"
    one_html = REPORT_DIR / "_tmp_onepager.html"
    main_pdf = REPORT_DIR / "分析报告.pdf"
    one_pdf = REPORT_DIR / "一页纸摘要.pdf"

    main_html.write_text(build_main_report_html(), encoding="utf-8")
    one_html.write_text(build_one_pager_html(), encoding="utf-8")

    render_pdf(main_html, main_pdf)
    render_pdf(one_html, one_pdf)

    # 校验页数与正文字数
    doc_main = fitz.open(main_pdf)
    doc_one = fitz.open(one_pdf)
    txt_main = "".join(page.get_text() for page in doc_main)
    zh_chars = sum(1 for ch in txt_main if "\u4e00" <= ch <= "\u9fff")
    print(f"分析报告.pdf -> 总页数: {len(doc_main)} 页 (含1页封面，正文 {len(doc_main)-1} 页) | 中文字数: {zh_chars}")
    print(f"一页纸摘要.pdf -> 总页数: {len(doc_one)} 页")
    doc_main.close()
    doc_one.close()

    # 清理临时 HTML（保留干净的交付包）
    main_html.unlink(missing_ok=True)
    one_html.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
