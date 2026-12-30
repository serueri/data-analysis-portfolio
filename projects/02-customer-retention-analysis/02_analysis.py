# -*- coding: utf-8 -*-
# %% [markdown]
# # 电商客户复购与留存分析（UCI Online Retail II · 真实交易 106.7 万行）
#
# - **数据**：UCI Machine Learning Repository《Online Retail II》（ID 502）—— 英国线上礼品零售商
#   **2009-12-01 ~ 2011-12-09 的真实交易流水**，原始 2 个 sheet 共 1,067,371 行 × 8 列
#   （Invoice / StockCode / Description / Quantity / InvoiceDate / Price / Customer ID / Country）。
#   这是**真实交易数据**（非模拟 / 非合成），每个数字都能回到原始明细。
# - **清洗**：去重 → 剔取消单（C 发票）→ 剔数量≤0 / 价格≤0 → 剔缺失客户 ID → 剔非商品科目
#   ⇒ 有效销售 790,702 行 / 5,852 客户 / 36,594 单 / **£1,737.7 万**。
# - **业务版**：月度大盘 → 客户复购结构与集中度 → RFM 八分层 → Cohort 留存 → 复购节奏与流失分水岭 → 地区/商品。
# - **技术版**：数据质量审计 → 快照时点 29 维客户 360 特征 → LR / LightGBM → SHAP → OOF 名单增益。
# - 本笔记本由 `02_analysis.py` 经 `nb_build.py` 执行生成，数字与图表均为真实运行输出。

# %%
import sys
import json
import pathlib
import warnings
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy import stats
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

from _common import setup_font, save_metrics, plotly_dashboard, kpi_cards, PALETTE, pct, fmt_k

setup_font()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
M = {}   # 指标字典 -> metrics.json
DASH = []  # plotly 图 -> 离线看板

clean = pd.read_parquet(ROOT / "data" / "online_retail_ii_clean.parquet")
orders = pd.read_parquet(ROOT / "data" / "orders_clean.parquet")
cust = pd.read_parquet(ROOT / "data" / "customer_rfm.parquet")
qa = json.loads((ROOT / "data" / "qa_report.json").read_text(encoding="utf-8"))

T0 = pd.Timestamp("2011-06-30 23:59:59")   # 建模观察截点（快照日）
T1 = T0 + pd.Timedelta(days=90)            # 标签窗口结束：2011-09-28 23:59:59
SNAP = pd.Timestamp("2011-12-10")          # 数据最后一天 2011-12-09 的次日（R 值基准）

print("有效明细", clean.shape, "| 订单", orders.shape, "| 客户", cust.shape)
print("日期范围:", clean.invoice_date.min(), "~", clean.invoice_date.max())
print("客户 RFM 前 3 行:")
print(cust.head(3).to_string(index=False))

# %% [markdown]
# # 一、业务版（客户运营 / 用户增长视角）
#
# ## B1 大盘：两年 £1,738 万，11 月是 2 月的 2.44 倍

# %%
mon = orders.groupby("ym").agg(销售额=("order_amount", "sum"), 订单数=("invoice", "count"),
                               买家数=("customer_id", "nunique"))
mon["客单价"] = mon["销售额"] / mon["订单数"]
new_by_month = orders.groupby("customer_id")["ym"].min().value_counts()
mon["新客数"] = new_by_month.reindex(mon.index).fillna(0).astype(int)
mon["新客占比"] = mon["新客数"] / mon["买家数"]
print(mon.assign(新客占比=(mon["新客占比"] * 100).round(1)).round(0).to_string())

full = mon.iloc[1:-1]   # 2010-01 ~ 2011-11，23 个完整自然月
cv_rev = full["销售额"].std() / full["销售额"].mean()
jan_nov_2011 = mon.loc["2011-01":"2011-11", "销售额"].sum()
jan_nov_2010 = mon.loc["2010-01":"2010-11", "销售额"].sum()
yoy = jan_nov_2011 / jan_nov_2010 - 1
mo = mon["销售额"].groupby(mon.index.str[5:].astype(int)).mean()
print("\n25 个月累计销售额 £%.0f 万 | 23 个完整月月度 CV %.1f%%" % (mon["销售额"].sum() / 1e4, cv_rev * 100))
print("2011 年 1–11 月 £%.0f 万 vs 2010 同期 £%.0f 万 → 同比 %+.2f%%" % (jan_nov_2011 / 1e4, jan_nov_2010 / 1e4, yoy * 100))
print("月份均值(£k):", (mo / 1e3).round(0).to_dict())
print("旺季 %d 月均值 £%.1f 万 vs 淡季 %d 月 £%.1f 万 → 峰谷比 %.2f×" % (mo.idxmax(), mo.max() / 1e4, mo.idxmin(), mo.min() / 1e4, mo.max() / mo.min()))
yearly = mon.assign(year=mon.index.str[:4]).groupby("year").agg(销售额=("销售额", "sum"), 订单数=("订单数", "sum"), 新客数=("新客数", "sum"))
print("\n年度（2011 截至 12-09，12 月仅 9 天）:\n", yearly.round(0).to_string())
new_yoy = yearly.loc["2011", "新客数"] / yearly.loc["2010", "新客数"] - 1
print("新客：2010 年 %d 人 → 2011 年 %d 人（%+.1f%%）；2011 收入持平靠存量复购" % (yearly.loc["2010", "新客数"], yearly.loc["2011", "新客数"], new_yoy * 100))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.1))
ax = axes[0]
x = np.arange(len(mon))
cols = [PALETTE[1] if m[5:] in ("09", "10", "11") else PALETTE[0] for m in mon.index]
ax.bar(x, mon["销售额"] / 1e4, color=cols, width=0.76)
ax.set_xticks(x[::2]); ax.set_xticklabels(mon.index[::2], rotation=45, ha="right", fontsize=7.5)
ax.set_ylabel("销售额(万£)"); ax.set_title("月度销售额（橙=9–11月旺季）与订单数")
ax2 = ax.twinx(); ax2.plot(x, mon["订单数"], color="#334155", lw=1.5, marker="o", ms=2.5)
ax2.set_ylabel("订单数"); ax2.grid(False)
ax = axes[1]
ax.bar(mo.index.astype(str), mo / 1e4, color=[PALETTE[1] if m in (10, 11) else PALETTE[0] for m in mo.index])
ax.set_title("月均值季节曲线：2 月最淡、11 月最旺"); ax.set_ylabel("月均销售额(万£)")
for i, v in enumerate(mo.values):
    ax.text(i, v / 1e4 + 1.5, f"{v/1e4:.0f}", ha="center", fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "01_月度大盘与季节.png", dpi=160, bbox_inches="tight")

fig_m = go.Figure()
fig_m.add_trace(go.Bar(x=mon.index.tolist(), y=(mon["销售额"] / 1e4).round(1).tolist(), name="月销售额(万£)",
                       marker_color=[PALETTE[1] if m[5:] in ("09", "10", "11") else PALETTE[0] for m in mon.index]))
fig_m.add_trace(go.Scatter(x=mon.index.tolist(), y=mon["订单数"].tolist(), name="订单数", mode="lines+markers",
                           line=dict(color="#334155", width=2), yaxis="y2"))
fig_m.update_layout(title="月度销售额与订单数（2009-12 ~ 2011-12）", template="plotly_white",
                    yaxis=dict(title="销售额(万£)"), yaxis2=dict(title="订单数", overlaying="y", side="right", showgrid=False))
DASH.append(fig_m)

M["大盘"] = {
    "累计销售额": round(float(mon["销售额"].sum()), 2), "订单数": int(mon["订单数"].sum()),
    "客户数": int(cust.shape[0]), "客单价": round(float(orders.order_amount.sum() / orders.invoice.nunique()), 2),
    "ARPU": round(float(orders.order_amount.sum() / cust.shape[0]), 2),
    "完整月数": int(len(full)), "月度CV": round(float(cv_rev), 4),
    "2011年1至11月同比": round(float(yoy), 4),
    "旺季月": int(mo.idxmax()), "旺季月均值": round(float(mo.max()), 2),
    "淡季月": int(mo.idxmin()), "淡季月均值": round(float(mo.min()), 2), "峰谷比": round(float(mo.max() / mo.min()), 2),
    "年度销售额": {str(k): round(float(v)) for k, v in yearly["销售额"].items()},
    "年度订单数": {str(k): int(v) for k, v in yearly["订单数"].items()},
    "年度新客": {str(k): int(v) for k, v in yearly["新客数"].items()},
    "新客同比": round(float(new_yoy), 4),
}

# %% [markdown]
# ## B2 客户结构：72.4% 的客户复购、贡献 96.8% 收入；Top10% 客户拿走 63.9%

# %%
def freq_bucket(n):
    if n == 1:
        return "1单"
    if n == 2:
        return "2单"
    if n <= 5:
        return "3-5单"
    if n <= 10:
        return "6-10单"
    if n <= 20:
        return "11-20单"
    return ">20单"

cust["频次档"] = cust["n_orders"].map(freq_bucket)
buckets = ["1单", "2单", "3-5单", "6-10单", "11-20单", ">20单"]
freq_tbl = cust.groupby("频次档").agg(客户数=("customer_id", "size"), 收入=("total_rev", "sum")).reindex(buckets)
freq_tbl["客户占比"] = freq_tbl["客户数"] / len(cust)
freq_tbl["收入占比"] = freq_tbl["收入"] / cust["total_rev"].sum()
print(freq_tbl.round(4).to_string())

rep = cust["n_orders"] >= 2
print("\n复购客户（≥2 单）: %.1f%% 的客户贡献 %.1f%% 的收入 | 一单一客: %.1f%% 客户 → %.1f%% 收入" % (
    rep.mean() * 100, cust.loc[rep, "total_rev"].sum() / cust["total_rev"].sum() * 100,
    (~rep).mean() * 100, cust.loc[~rep, "total_rev"].sum() / cust["total_rev"].sum() * 100))

rev_sorted = cust["total_rev"].sort_values(ascending=False).values
cum_rev = rev_sorted.cumsum() / rev_sorted.sum()
conc = {f"Top{q}%": round(float(cum_rev[int(len(cum_rev) * q / 100) - 1]), 4) for q in (1, 5, 10, 20, 30, 50)}
print("收入集中度:", {k: f"{v:.1%}" for k, v in conc.items()})

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1))
ax = axes[0]
xx = np.arange(len(buckets)); w = 0.38
b1 = ax.bar(xx - w / 2, freq_tbl["客户占比"] * 100, w, label="客户占比", color=PALETTE[0])
b2 = ax.bar(xx + w / 2, freq_tbl["收入占比"] * 100, w, label="收入占比", color=PALETTE[1])
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}", ha="center", fontsize=7.5)
ax.set_xticks(xx); ax.set_xticklabels(buckets); ax.set_ylabel("%"); ax.set_ylim(0, 60)
ax.set_title("按购买次数分档：客户占比 vs 收入占比"); ax.legend(fontsize=8, frameon=False)
ax = axes[1]
cx = np.arange(1, len(cum_rev) + 1) / len(cum_rev) * 100
ax.plot(np.r_[0, cx], np.r_[0, cum_rev * 100], color=PALETTE[0], lw=2)
ax.plot([0, 100], [0, 100], ls="--", color="#94A3B8", lw=1.2, label="随机线")
for q in (10, 20):
    qy = cum_rev[int(len(cum_rev) * q / 100) - 1] * 100
    ax.scatter([q], [qy], color=PALETTE[3], zorder=5)
    ax.annotate(f"Top{q}% 客户 → {qy:.1f}% 收入", (q, qy), textcoords="offset points", xytext=(8, -12), fontsize=8)
ax.set_xlabel("客户累计占比 %（按消费额降序）"); ax.set_ylabel("收入累计占比 %")
ax.set_title("收入洛伦兹曲线：Top10% 客户贡献 63.9%"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "02_客户复购结构与集中度.png", dpi=160, bbox_inches="tight")

fig_c = go.Figure()
fig_c.add_trace(go.Scatter(x=np.r_[0, cx].round(1).tolist(), y=np.r_[0, cum_rev * 100].round(1).tolist(), name="累计收入占比",
                           line=dict(color=PALETTE[0], width=3), fill="tozeroy", fillcolor="rgba(37,99,235,0.08)"))
fig_c.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="随机线", line=dict(color="#94A3B8", dash="dash")))
fig_c.update_layout(title="客户收入洛伦兹曲线（Top10% → 63.9%，Top20% → 77.2%）", template="plotly_white",
                    xaxis=dict(title="客户累计占比 %"), yaxis=dict(title="收入累计占比 %"))
DASH.append(fig_c)

M["客户结构"] = {
    "频次分档": {k: {"客户数": int(v.客户数), "客户占比": round(float(v.客户占比), 4), "收入占比": round(float(v.收入占比), 4)}
               for k, v in freq_tbl.iterrows()},
    "复购客户占比": round(float(rep.mean()), 4),
    "复购客户收入占比": round(float(cust.loc[rep, "total_rev"].sum() / cust["total_rev"].sum()), 4),
    "集中度": conc,
}

# %% [markdown]
# ## B3 RFM 八分层：21.9% 的「重要价值」客户贡献 68.2% 收入

# %%
seg_order = ["重要价值", "重要保持", "重要发展", "重要挽留", "一般价值", "一般保持", "一般发展", "一般挽留"]
seg = cust.groupby("segment").agg(人数=("customer_id", "size"), 收入=("total_rev", "sum"),
                                  平均R=("recency_days", "mean"), 平均F=("n_orders", "mean"),
                                  平均M=("total_rev", "mean"), 客单价=("avg_order_value", "mean")).reindex(seg_order)
seg["人数占比"] = seg["人数"] / len(cust)
seg["收入占比"] = seg["收入"] / cust["total_rev"].sum()
print(seg[["人数", "收入", "平均R", "平均F", "平均M", "客单价"]].round(1).to_string())
print("\n(占比 %):")
print((seg[["人数占比", "收入占比"]] * 100).round(1).to_string())
core = seg.loc[["重要价值", "重要保持"]].sum()
print("\n重要价值 + 重要保持: %.1f%% 客户 → %.1f%% 收入 | 重要价值: %.1f%% 客户 → %.1f%% 收入" % (
    core["人数占比"] * 100, core["收入占比"] * 100, seg.loc["重要价值", "人数占比"] * 100, seg.loc["重要价值", "收入占比"] * 100))
print("一般挽留: %.1f%% 客户 → %.1f%% 收入 | 重要挽留: %.1f%% 客户 → %.1f%% 收入" % (
    seg.loc["一般挽留", "人数占比"] * 100, seg.loc["一般挽留", "收入占比"] * 100,
    seg.loc["重要挽留", "人数占比"] * 100, seg.loc["重要挽留", "收入占比"] * 100))

fig, ax = plt.subplots(figsize=(10.6, 4.4))
yy = np.arange(len(seg_order))[::-1]; h = 0.38
ax.barh(yy + h / 2, seg["人数占比"] * 100, h, label="人数占比", color=PALETTE[0])
ax.barh(yy - h / 2, seg["收入占比"] * 100, h, label="收入占比", color=PALETTE[1])
for i, (a, b) in enumerate(zip(seg["人数占比"] * 100, seg["收入占比"] * 100)):
    ax.text(a + 0.6, yy[i] + h / 2, f"{a:.1f}%", va="center", fontsize=7.5)
    ax.text(b + 0.6, yy[i] - h / 2, f"{b:.1f}%", va="center", fontsize=7.5)
ax.set_yticks(yy); ax.set_yticklabels(seg_order); ax.set_xlabel("%"); ax.set_xlim(0, 80)
ax.set_title("RFM 八分层：人数占比 vs 收入占比（R/F/M 五档打分，≥4 分为高）")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "03_RFM八分层.png", dpi=160, bbox_inches="tight")

fig_rfm = go.Figure()
fig_rfm.add_trace(go.Bar(y=seg_order[::-1], x=(seg["人数占比"] * 100).round(1).tolist(), name="人数占比", orientation="h", marker_color=PALETTE[0]))
fig_rfm.add_trace(go.Bar(y=seg_order[::-1], x=(seg["收入占比"] * 100).round(1).tolist(), name="收入占比", orientation="h", marker_color=PALETTE[1]))
fig_rfm.update_layout(barmode="group", title="RFM 八分层：人数占比 vs 收入占比(%)", template="plotly_white")
DASH.append(fig_rfm)

M["RFM"] = {k: {"人数": int(v.人数), "人数占比": round(float(v.人数占比), 4), "收入占比": round(float(v.收入占比), 4),
                "平均R天": round(float(v.平均R), 1), "平均F单": round(float(v.平均F), 1), "平均M英镑": round(float(v.平均M), 0)}
           for k, v in seg.iterrows()}
M["RFM"]["重要价值加重要保持"] = {"人数占比": round(float(core["人数占比"]), 4), "收入占比": round(float(core["收入占比"]), 4)}

# %% [markdown]
# ## B4 Cohort 留存：次月留存 20.4%，第 6 月 16.8%、第 12 月 16.7%，2010 年客户 63.2% 在 2011 年复购

# %%
cc = clean[["customer_id", "ym"]].drop_duplicates()
cc["cohort"] = cc.groupby("customer_id")["ym"].transform("min")
cc["ci"] = cc["ym"].str.replace("-", "").astype(int)
cc["co_i"] = cc["cohort"].str.replace("-", "").astype(int)
cc["m_idx"] = (cc["ci"] // 100 - cc["co_i"] // 100) * 12 + (cc["ci"] % 100 - cc["co_i"] % 100)
mat_c = cc.groupby(["cohort", "m_idx"])["customer_id"].nunique().unstack()
sizes = cc.groupby("cohort")["customer_id"].nunique()
ret = mat_c.div(sizes, axis=0).reindex(columns=range(0, 13))
ret_masked = ret.copy()
for co in ret_masked.index:
    max_m = (2011 - int(co[:4])) * 12 + (12 - int(co[5:]))
    ret_masked.loc[co, [c for c in ret_masked.columns if c > max_m]] = np.nan
print("Cohort 人数(前 8 个月):", sizes.head(8).to_dict(), "... 共", len(sizes), "个 cohort")
print("\n月度 Cohort 留存矩阵（行=首购月，列=第 M 月有购买客户占比）:")
print((ret_masked * 100).round(1).to_string())
avg_ret = ret_masked.drop(index="2009-12").loc[:, 1:].mean()
print("\n剔除 2009-12 起始月后各月平均留存(%):", (avg_ret * 100).round(1).to_dict())

b2010 = set(orders.loc[orders.order_date.dt.year == 2010, "customer_id"])
b2011 = set(orders.loc[orders.order_date.dt.year == 2011, "customer_id"])
ret_2011 = len(b2010 & b2011) / len(b2010)
print("2010 年买家 %d 人 → 2011 年仍在购 %d 人，年度留存 %.1f%%" % (len(b2010), len(b2010 & b2011), ret_2011 * 100))

fig, ax = plt.subplots(figsize=(12.8, 8.6))
data = ret_masked.values.astype(float) * 100
im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=0, vmax=45)
ax.set_xticks(range(ret_masked.shape[1])); ax.set_xticklabels([f"M{c}" for c in ret_masked.columns])
ax.set_yticks(range(len(ret_masked.index))); ax.set_yticklabels(ret_masked.index, fontsize=7)
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        if not np.isnan(data[i, j]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=6.4,
                    color="white" if data[i, j] > 28 else "#1e293b")
ax.set_title("月度 Cohort 留存热力图（首购月 × 首购后第 M 月有购买占比，单位 %；空白=尚未观测）", fontsize=11)
ax.set_xlabel("首购后月数 M")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
fig.tight_layout(); fig.savefig(FIG / "04_cohort留存热力图.png", dpi=160, bbox_inches="tight")

fig_coh = go.Figure(go.Heatmap(
    z=(ret_masked * 100).round(1).values.tolist(), x=[f"M{c}" for c in ret_masked.columns], y=ret_masked.index.tolist(),
    colorscale="YlGnBu", colorbar=dict(title="留存%"), hoverongaps=False))
fig_coh.update_layout(title="月度 Cohort 留存热力图（%）", template="plotly_white", yaxis=dict(autorange="reversed"))
DASH.append(fig_coh)

M["留存"] = {
    "cohort数": int(len(sizes)), "cohort人数": {k: int(v) for k, v in sizes.items()},
    "平均留存_M1_M12": {f"M{k}": round(float(v), 4) for k, v in avg_ret.items()},
    "2010至2011年度留存": round(float(ret_2011), 4),
    "矩阵": {co: [None if np.isnan(x) else round(float(x), 4) for x in ret_masked.loc[co].values] for co in ret_masked.index},
}

# %% [markdown]
# ## B5 复购节奏与流失分水岭：82.8% 的相邻订单间隔 ≤90 天，90 天未回购后复购率跌破 5 成

# %%
o = orders.sort_values(["customer_id", "order_date"]).reset_index(drop=True)
o["gap_days"] = o.groupby("customer_id")["order_date"].diff().dt.total_seconds() / 86400
gaps = o["gap_days"].dropna()
print("相邻订单间隔: n=%d | 中位 %.0f 天 | 均值 %.1f 天 | P75 %.0f 天 | P90 %.0f 天 | ≤90 天占比 %.1f%%" % (
    len(gaps), gaps.median(), gaps.mean(), gaps.quantile(.75), gaps.quantile(.9), (gaps <= 90).mean() * 100))

second = o.loc[o.groupby("customer_id").cumcount() == 1].set_index("customer_id")["order_date"]
first_dt = cust.set_index("customer_id")["first_order"]
tt2 = (second - first_dt.reindex(second.index)).dt.total_seconds() / 86400
print("首购→二购: n=%d | 中位 %.0f 天 | ≤30 天 %.1f%% | ≤60 天 %.1f%% | ≤90 天 %.1f%% | ≤180 天 %.1f%%" % (
    len(tt2), tt2.median(), (tt2 <= 30).mean() * 100, (tt2 <= 60).mean() * 100, (tt2 <= 90).mean() * 100, (tt2 <= 180).mean() * 100))

pre_last = orders.loc[orders.order_date <= T0].groupby("customer_id")["order_date"].max()
snap_rec = (T0 - pre_last).dt.days
fut_ids = set(orders.loc[(orders.order_date > T0) & (orders.order_date <= T1), "customer_id"])
snap_tbl = pd.DataFrame({"recency": snap_rec})
snap_tbl["y"] = snap_tbl.index.isin(fut_ids).astype(int)
bins = [-1, 30, 60, 90, 120, 180, 270, 365, 10 ** 5]
labels = ["≤30天", "31-60天", "61-90天", "91-120天", "121-180天", "181-270天", "271-365天", ">365天"]
snap_tbl["R档"] = pd.cut(snap_tbl["recency"], bins=bins, labels=labels)
churn_tbl = snap_tbl.groupby("R档", observed=True).agg(人数=("y", "size"), 未来90天复购率=("y", "mean"))
churn_tbl["人数占比"] = churn_tbl["人数"] / len(snap_tbl)
print("\n以 2011-06-30 为观察日：R 分桶 → 未来 90 天（至 09-28）复购率（全体 %.1f%%）:" % (snap_tbl["y"].mean() * 100))
print(churn_tbl.round(3).to_string())

rec_end = (SNAP - orders.groupby("customer_id")["order_date"].max()).dt.days
print("\n截至 2011-12-10：R>90 天客户占 %.1f%%，R>180 天占 %.1f%%，R>365 天占 %.1f%%" % (
    (rec_end > 90).mean() * 100, (rec_end > 180).mean() * 100, (rec_end > 365).mean() * 100))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.2))
ax = axes[0]
tt = tt2.clip(upper=365)
bins_g = np.arange(0, 376, 15)
h, edges = np.histogram(tt, bins=bins_g)
ax.bar(edges[:-1], h / len(tt2) * 100, width=14, align="edge", color=PALETTE[0], alpha=0.85, label="人数占比")
ax.set_xlabel("首购 → 第二次购买间隔（天，>365 截断）"); ax.set_ylabel("人数占比 %")
ax2 = ax.twinx()
ax2.plot(edges[:-1] + 7, (np.cumsum(h) / len(tt2) * 100), color=PALETTE[1], lw=2, label="累计 %")
ax2.set_ylabel("累计占比 %"); ax2.grid(False)
ax.axvline(57, ls="--", color=PALETTE[3], lw=1.3)
ax.text(59, ax.get_ylim()[1] * 0.86, "中位 57 天", color=PALETTE[3], fontsize=8)
ax.set_title("首购→二购间隔分布：63.2% 在 90 天内完成")
ax = axes[1]
ax.bar(churn_tbl.index.astype(str), churn_tbl["未来90天复购率"] * 100, color=[PALETTE[2] if x >= 50 else PALETTE[0] for x in churn_tbl["未来90天复购率"] * 100])
for i, (v, n) in enumerate(zip(churn_tbl["未来90天复购率"] * 100, churn_tbl["人数"])):
    ax.text(i, v + 1.2, f"{v:.0f}%\nn={n}", ha="center", fontsize=7.2)
ax.axhline(snap_tbl["y"].mean() * 100, ls="--", color="#94A3B8", lw=1.2)
ax.set_ylim(0, 82); ax.set_ylabel("未来 90 天复购率 %")
ax.tick_params(axis="x", labelsize=7.5)
ax.set_title("R 分桶 → 未来 90 天复购率（全体 34.1% 虚线）")
fig.tight_layout(); fig.savefig(FIG / "05_复购间隔与流失分水岭.png", dpi=160, bbox_inches="tight")

fig_gap = go.Figure()
fig_gap.add_trace(go.Bar(x=(edges[:-1] + 7).tolist(), y=(h / len(tt2) * 100).round(1).tolist(), name="人数占比%", marker_color=PALETTE[0]))
fig_gap.update_layout(title="首购→二购间隔分布（天；中位 57 天，≤90 天占 63.2%）", template="plotly_white",
                      xaxis=dict(title="间隔天数"), yaxis=dict(title="人数占比 %"))
DASH.append(fig_gap)

fig_churn = go.Figure()
fig_churn.add_trace(go.Bar(x=churn_tbl.index.astype(str).tolist(), y=(churn_tbl["未来90天复购率"] * 100).round(1).tolist(),
                           marker_color=PALETTE[0], text=[f"{v:.0f}%" for v in churn_tbl["未来90天复购率"] * 100], textposition="outside"))
fig_churn.add_hline(y=round(float(snap_tbl["y"].mean() * 100), 1), line_dash="dash", line_color="#94A3B8")
fig_churn.update_layout(title="R 分桶 → 未来 90 天复购率（%）：90 天是分水岭", template="plotly_white",
                        yaxis=dict(title="未来 90 天复购率 %", range=[0, 85]))
DASH.append(fig_churn)

M["复购节奏"] = {
    "相邻订单间隔_中位天": round(float(gaps.median()), 1), "相邻订单间隔_均值天": round(float(gaps.mean()), 1),
    "相邻订单间隔_P75": round(float(gaps.quantile(.75)), 1), "相邻订单间隔_P90": round(float(gaps.quantile(.9)), 1),
    "相邻订单间隔_90天内占比": round(float((gaps <= 90).mean()), 4),
    "首购二购_n": int(len(tt2)), "首购二购_中位天": round(float(tt2.median()), 1),
    "首购二购_30天内": round(float((tt2 <= 30).mean()), 4), "首购二购_60天内": round(float((tt2 <= 60).mean()), 4),
    "首购二购_90天内": round(float((tt2 <= 90).mean()), 4), "首购二购_180天内": round(float((tt2 <= 180).mean()), 4),
}
M["流失分水岭"] = {
    "观察日": "2011-06-30", "窗口": "2011-07-01~2011-09-28", "整体复购率": round(float(snap_tbl["y"].mean()), 4),
    "分桶": {str(k): {"人数": int(v.人数), "占比": round(float(v.人数占比), 4), "未来90天复购率": round(float(v.未来90天复购率), 4)} for k, v in churn_tbl.iterrows()},
    "R大于90天占比_截至2011-12-10": round(float((rec_end > 90).mean()), 4),
    "R大于180天占比_截至2011-12-10": round(float((rec_end > 180).mean()), 4),
}

# %% [markdown]
# ## B6 地区与商品：83.8% 收入来自英国；海外客单价 £869 是本土的 2 倍；SKU 长尾（Top10 仅 7.9%）

# %%
uk = clean[clean.country == "United Kingdom"]
nonuk = clean[clean.country != "United Kingdom"]
uk_share = uk.line_amt.sum() / clean.line_amt.sum()
print("英国: %d 客户 | 收入占比 %.1f%% | 客单价 £%.0f | ARPU £%.0f" % (
    uk.customer_id.nunique(), uk_share * 100, uk.line_amt.sum() / uk.invoice.nunique(), uk.line_amt.sum() / uk.customer_id.nunique()))
print("海外: %d 客户 | 收入占比 %.1f%% | 客单价 £%.0f | ARPU £%.0f" % (
    nonuk.customer_id.nunique(), (1 - uk_share) * 100, nonuk.line_amt.sum() / nonuk.invoice.nunique(), nonuk.line_amt.sum() / nonuk.customer_id.nunique()))
prod = (clean.assign(description=clean["description"].fillna("(无描述)"))
        .groupby(["stock_code", "description"]).agg(收入=("line_amt", "sum"), 件数=("quantity", "sum")).sort_values("收入", ascending=False))
top10_share = prod["收入"].head(10).sum() / prod["收入"].sum()
print("\nSKU 数 %d | Top10 SKU 收入占比 %.1f%% | Top1 单品 %.1f%% | Top50 占比 %.1f%%" % (
    len(prod), top10_share * 100, prod["收入"].iloc[0] / prod["收入"].sum() * 100, prod["收入"].head(50).sum() / prod["收入"].sum() * 100))
print(prod.head(5).round(0).to_string())
print("\n国家收入 Top6:\n", (clean.groupby("country")["line_amt"].sum().sort_values(ascending=False).head(6) / 1e4).round(1).to_string())
M["地区商品"] = {
    "英国收入占比": round(float(uk_share), 4), "英国客单价": round(float(uk.line_amt.sum() / uk.invoice.nunique()), 2),
    "海外客单价": round(float(nonuk.line_amt.sum() / nonuk.invoice.nunique()), 2),
    "英国客户数": int(uk.customer_id.nunique()), "海外客户数": int(nonuk.customer_id.nunique()),
    "SKU数": int(len(prod)), "Top10_SKU收入占比": round(float(top10_share), 4),
}

# %% [markdown]
# # 二、技术版（数据质量 → 特征 → 模型 → 解释 → 名单）
#
# ## T1 数据质量审计：24.3 万行缺客户 ID（22.8%）、1.2 万行重复、£153 万取消单

# %%
fun = pd.DataFrame(qa["清洗漏斗"])
raw_n = qa["数据概况"]["原始行数"]
print(fun.to_string(index=False))
print("\n原始 %d 行 → 有效销售 %d 行，保留 %.1f%%（剔除 %d 行）" % (raw_n, len(clean), len(clean) / raw_n * 100, raw_n - len(clean)))
print("缺失客户 ID: %d 行（%.1f%%），占正向销售额 %.1f%% → 客户级分析必须剔除，否则 R/F/M 被 %.1f 万行匿名订单污染" % (
    qa["字段缺失"]["customer_id_缺失行"], qa["字段缺失"]["customer_id_缺失占比"] * 100,
    qa["字段缺失"]["缺customer_id且数量>0的销售额占比"] * 100, qa["字段缺失"]["customer_id_缺失行"] / 1e4))
print("取消单(C 发票): %d 行 / %d 张 / £%.0f 万，相当于有效销售额的 %.1f%%；整行重复 %d 行（%.1f%%）" % (
    qa["质量异常"]["取消单C发票_行"], qa["质量异常"]["取消单C发票_发票数"], qa["质量异常"]["取消单金额_abs"] / 1e4,
    qa["清洗后"]["取消金额占有效销售额"] * 100, qa["质量异常"]["整行重复_行"], qa["质量异常"]["整行重复_占比"] * 100))
print("其他：非取消负数量 %d 行 / 零价格 %d 行 / 负价格 %d 行 / 非商品科目（POST、M、BANK CHARGES…）收入占 %.1f%%" % (
    qa["质量异常"]["非取消负数量_行"], qa["质量异常"]["零价格_行"], qa["质量异常"]["负价格_行"],
    qa["质量异常"]["非商品类科目收入占比"] * 100))

fig_fun = go.Figure(go.Bar(x=fun["剩余行数"].tolist(), y=fun["步骤"].tolist(), orientation="h",
                           marker_color=PALETTE[0], text=[f"{v:,}" for v in fun["剩余行数"]], textposition="outside"))
fig_fun.update_layout(title="清洗漏斗：1,067,371 → 790,702 行", template="plotly_white", xaxis=dict(range=[0, 1_300_000]),
                      yaxis=dict(autorange="reversed"))
DASH.append(fig_fun)

M["审计"] = {"清洗漏斗": qa["清洗漏斗"], "原始行数": raw_n, "有效行数": int(len(clean)),
            "保留率": round(float(len(clean) / raw_n), 4), "缺失客户ID占比": qa["字段缺失"]["customer_id_缺失占比"],
            "重复行": qa["质量异常"]["整行重复_行"], "取消单行": qa["质量异常"]["取消单C发票_行"],
            "取消单金额": qa["质量异常"]["取消单金额_abs"], "取消金额占有效销售": qa["清洗后"]["取消金额占有效销售额"]}

# %% [markdown]
# ## T2 快照与特征：2011-06-30 时点的 29 维客户 360 特征，预测未来 90 天是否复购
#
# 只看 T0 之前的历史（防未来信息泄漏），标签 = 2011-07-01 ~ 2011-09-28 是否有购买。
# 全量客户 5,016 人（T0 前有购买），正样本 1,711 人（34.1%）。

# %%
FEATURE_CN = {
    "recency": "最近购买间隔R(天)", "tenure": "在网天数", "n_orders": "历史订单数F", "total_rev": "历史消费额M(£)",
    "total_qty": "历史件数", "aov": "平均客单价(£)", "max_order": "最大单笔(£)", "first_order": "首单金额(£)",
    "avg_qty_order": "单均件数", "avg_sku_order": "单均SKU数", "avg_price": "平均单价(£)",
    "interval_mean": "平均间隔(天)", "interval_std": "间隔标准差(天)", "last_gap": "上次间隔(天)",
    "orders_30d": "近30天订单数", "rev_30d": "近30天消费(£)", "orders_90d": "近90天订单数", "rev_90d": "近90天消费(£)",
    "orders_180d": "近180天订单数", "rev_180d": "近180天消费(£)", "rev_share_180d": "近180天消费占比",
    "active_months": "活跃月数", "orders_per_month": "月均订单数", "n_skus": "购买SKU数",
    "cancel_cnt": "取消单次数", "cancel_amt": "取消金额(£)", "cancel_rate": "取消率", "is_uk": "是否英国(1/0)", "n_countries": "购买国家数",
}
FEATS = list(FEATURE_CN.keys())
assert len(FEATS) == 29

hist = orders[orders.order_date <= T0].sort_values(["customer_id", "order_date"]).copy()
g = hist.groupby("customer_id")
feat = pd.DataFrame(index=g.size().index)
feat.index.name = "customer_id"
feat["recency"] = (T0 - g.order_date.max()).dt.days
feat["tenure"] = (T0 - g.order_date.min()).dt.days
feat["n_orders"] = g.invoice.count()
feat["total_rev"] = g.order_amount.sum()
feat["total_qty"] = g.total_qty.sum()
feat["aov"] = g.order_amount.mean()
feat["max_order"] = g.order_amount.max()
feat["first_order"] = g.order_amount.first()
feat["avg_qty_order"] = feat["total_qty"] / feat["n_orders"]
feat["avg_sku_order"] = g.n_skus.mean()
feat["avg_price"] = feat["total_rev"] / feat["total_qty"]
feat["interval_mean"] = g.order_date.apply(lambda s: s.diff().dt.total_seconds().div(86400).mean() if len(s) > 1 else np.nan)
feat["interval_std"] = g.order_date.apply(lambda s: s.diff().dt.total_seconds().div(86400).std() if len(s) > 1 else np.nan)
feat["last_gap"] = g.order_date.apply(lambda s: s.diff().dt.total_seconds().div(86400).iloc[-1] if len(s) > 1 else np.nan)
for w in (30, 90, 180):
    sub = hist[hist.order_date > T0 - pd.Timedelta(days=w)].groupby("customer_id")
    feat[f"orders_{w}d"] = sub.invoice.count()
    feat[f"rev_{w}d"] = sub.order_amount.sum()
win_cols = ["orders_30d", "rev_30d", "orders_90d", "rev_90d", "orders_180d", "rev_180d"]
feat[win_cols] = feat[win_cols].fillna(0)
feat["rev_share_180d"] = feat["rev_180d"] / feat["total_rev"]
feat["active_months"] = hist.groupby("customer_id")["ym"].nunique()
feat["orders_per_month"] = feat["n_orders"] / feat["active_months"]
hc = clean[clean.invoice_date <= T0]
feat["n_skus"] = hc.groupby("customer_id")["stock_code"].nunique()
feat["n_countries"] = hc.groupby("customer_id")["country"].nunique()
feat["is_uk"] = (hc.groupby("customer_id")["country"].first() == "United Kingdom").astype(int)
cancel = pd.read_parquet(ROOT / "data" / "cancel_clean.parquet")
cc0 = cancel[cancel.invoice_date <= T0]
feat["cancel_cnt"] = cc0.groupby("customer_id")["invoice"].nunique()
feat["cancel_amt"] = -cc0.groupby("customer_id")["line_amt"].sum()
feat[["cancel_cnt", "cancel_amt"]] = feat[["cancel_cnt", "cancel_amt"]].fillna(0)
feat["cancel_rate"] = feat["cancel_cnt"] / (feat["n_orders"] + feat["cancel_cnt"])
fut = orders[(orders.order_date > T0) & (orders.order_date <= T1)]
feat["y"] = feat.index.isin(set(fut["customer_id"])).astype(int)
feat["future_rev"] = fut.groupby("customer_id")["order_amount"].sum().reindex(feat.index).fillna(0)
feat = feat[FEATS + ["y", "future_rev"]]
feat.to_parquet(ROOT / "data" / "snapshot_features.parquet")
print("快照特征矩阵:", feat.shape[0], "行 ×", len(FEATS), "个特征 | 正样本", int(feat.y.sum()), "(%.1f%%)" % (feat.y.mean() * 100))
print("缺失值(前 5):", feat[FEATS].isna().sum().sort_values(ascending=False).head(5).to_dict())
print("\n复购 vs 未复购 特征中位数对比:")
print(feat.groupby("y")[["recency", "n_orders", "total_rev", "orders_180d", "last_gap"]].median().round(1).to_string())

# %% [markdown]
# ## T3 复购预测：LR vs LightGBM（80/20 分层抽样，random_state=42，5 折 CV）

# %%
X = feat[FEATS]
y = feat["y"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("训练集 %d / 测试集 %d | 训练正样本率 %.3f / 测试 %.3f" % (len(X_tr), len(X_te), y_tr.mean(), y_te.mean()))

lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
               ("lr", LogisticRegression(max_iter=2000, random_state=42))])
lgbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42,
                          n_jobs=1, verbosity=-1)


def ks_stat(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def topk_metrics(y_true, y_prob, k=0.10):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    n = int(len(y_true) * k)
    idx = np.argsort(-y_prob)[:n]
    precision = y_true[idx].mean()
    return {"n": n, "precision": float(precision), "recall": float(y_true[idx].sum() / y_true.sum()),
            "lift": float(precision / y_true.mean())}


def eval_all(y_true, y_prob):
    return {"AUC": float(roc_auc_score(y_true, y_prob)), "PR_AUC": float(average_precision_score(y_true, y_prob)),
            "KS": ks_stat(y_true, y_prob), "Lift@10%": topk_metrics(y_true, y_prob, 0.10)["lift"]}


rows = []
# 基线：仅 RFM 3 维的 LR
rfm3 = ["recency", "n_orders", "total_rev"]
lr3 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                ("lr", LogisticRegression(max_iter=2000, random_state=42))]).fit(X_tr[rfm3], y_tr)
p_lr3 = lr3.predict_proba(X_te[rfm3])[:, 1]
rows.append({"模型": "LR-仅RFM3维(基线)", **eval_all(y_te, p_lr3), "OOF_AUC": np.nan})

lr.fit(X_tr, y_tr)
p_lr = lr.predict_proba(X_te)[:, 1]
oof_lr = cross_val_predict(lr, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
rows.append({"模型": "逻辑回归LR", **eval_all(y_te, p_lr), "OOF_AUC": float(roc_auc_score(y, oof_lr))})

lgbm.fit(X_tr, y_tr)
p_lgb = lgbm.predict_proba(X_te)[:, 1]
oof_lgb = cross_val_predict(lgbm, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
rows.append({"模型": "LightGBM", **eval_all(y_te, p_lgb), "OOF_AUC": float(roc_auc_score(y, oof_lgb))})
mdf = pd.DataFrame(rows)
print("\n模型对比（测试集 1,004 人 + 全量 5 折 OOF）:")
print(mdf.round(4).to_string(index=False))

# 消融：去掉 recency 之后
lgbm_nr = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42,
                             n_jobs=1, verbosity=-1)
oof_nr = cross_val_predict(lgbm_nr, X.drop(columns=["recency"]), y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
auc_nr = float(roc_auc_score(y, oof_nr))
print("\n消融：LightGBM 去 recency → OOF AUC %.4f（全量 %.4f，差 %+.4f）；仅 RFM3 维 LR 测试 AUC %.4f（全量 LR %.4f）" % (
    auc_nr, roc_auc_score(y, oof_lgb), auc_nr - roc_auc_score(y, oof_lgb), roc_auc_score(y_te, p_lr3), roc_auc_score(y_te, p_lr)))

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
ax = axes[0]
for name, p, c in [("LR-仅RFM3维", p_lr3, "#94A3B8"), ("逻辑回归LR", p_lr, PALETTE[1]), ("LightGBM", p_lgb, PALETTE[0])]:
    fpr, tpr, _ = roc_curve(y_te, p)
    ax.plot(fpr, tpr, lw=2, color=c, label=f"{name} AUC={roc_auc_score(y_te, p):.3f}")
ax.plot([0, 1], [0, 1], ls="--", color="#CBD5E1", lw=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("测试集 ROC 曲线"); ax.legend(fontsize=8, frameon=False)
ax = axes[1]
for name, p, c in [("LR-仅RFM3维", p_lr3, "#94A3B8"), ("逻辑回归LR", p_lr, PALETTE[1]), ("LightGBM", p_lgb, PALETTE[0])]:
    pr, rc, _ = precision_recall_curve(y_te, p)
    ax.plot(rc, pr, lw=2, color=c, label=f"{name} PR-AUC={average_precision_score(y_te, p):.3f}")
ax.axhline(y_te.mean(), ls="--", color="#CBD5E1", lw=1)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("测试集 PR 曲线（基线=34.1%）"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "06_ROC与PR曲线.png", dpi=160, bbox_inches="tight")

fig_roc = go.Figure()
for name, p, c in [("LR-仅RFM3维", p_lr3, "#94A3B8"), ("逻辑回归LR", p_lr, PALETTE[1]), ("LightGBM", p_lgb, PALETTE[0])]:
    fpr, tpr, _ = roc_curve(y_te, p)
    fig_roc.add_trace(go.Scatter(x=fpr.round(3).tolist(), y=tpr.round(3).tolist(), mode="lines",
                                 name=f"{name} AUC={roc_auc_score(y_te, p):.3f}", line=dict(color=c, width=2.5)))
fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机", line=dict(color="#CBD5E1", dash="dash")))
fig_roc.update_layout(title="测试集 ROC 曲线：LightGBM 0.847 / LR 0.841 / RFM3维 0.833", template="plotly_white",
                      xaxis=dict(title="FPR"), yaxis=dict(title="TPR"))
DASH.append(fig_roc)

M["模型"] = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) and not pd.isna(v) else (None if pd.isna(v) else v))
             for k, v in r.items()} for r in rows]
M["模型参数"] = {
    "LR": "SimpleImputer(median) → StandardScaler → LogisticRegression(max_iter=2000, random_state=42)",
    "LightGBM": "n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42",
    "切分": "train_test_split(test_size=0.2, stratify=y, random_state=42); StratifiedKFold(5, shuffle=True, random_state=42)",
}
M["消融"] = {"LightGBM_OOF_AUC": round(float(roc_auc_score(y, oof_lgb)), 4), "去recency_OOF_AUC": round(auc_nr, 4),
            "LR_RFM3维_测试AUC": round(float(roc_auc_score(y_te, p_lr3)), 4), "LR_全量_测试AUC": round(float(roc_auc_score(y_te, p_lr)), 4)}

# %% [markdown]
# ## T4 SHAP：R（最近购买间隔）是第一驱动，近 180 天订单节奏次之

# %%
explainer = shap.TreeExplainer(lgbm)
sv = explainer.shap_values(X_te)
if isinstance(sv, list):
    sv = sv[1]
sv = np.asarray(sv)
shap_imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
shap_cn = shap_imp.rename(index=FEATURE_CN)
print("SHAP 平均绝对贡献 Top12:")
print(shap_cn.head(12).round(4).to_string())

fig, ax = plt.subplots(figsize=(9.2, 5.2))
top12 = shap_cn.head(12)[::-1]
ax.barh(range(len(top12)), top12.values, color=PALETTE[0])
ax.set_yticks(range(len(top12))); ax.set_yticklabels(top12.index, fontsize=8.5)
for i, v in enumerate(top12.values):
    ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=7.5)
ax.set_xlabel("mean(|SHAP|)（对 log-odds 的平均绝对贡献）")
ax.set_title("SHAP 特征重要性 Top12（LightGBM，测试集 1,004 人）")
fig.tight_layout(); fig.savefig(FIG / "07_SHAP特征贡献.png", dpi=160, bbox_inches="tight")

fig_shap = go.Figure(go.Bar(x=shap_cn.head(10)[::-1].round(4).tolist(), y=shap_cn.head(10)[::-1].index.tolist(), orientation="h",
                            marker_color=PALETTE[4], text=shap_cn.head(10)[::-1].round(3).tolist(), textposition="outside"))
fig_shap.update_layout(title="SHAP 特征贡献 Top10（mean|SHAP|）", template="plotly_white", xaxis=dict(title="mean(|SHAP|)"))
DASH.append(fig_shap)

M["SHAP"] = {str(k): round(float(v), 4) for k, v in shap_cn.head(12).items()}

# %% [markdown]
# ## T5 名单效率：OOF 概率 Top10% 名单 501 人 → 命中 453 人、精准率 90.4%、Lift 2.65×

# %%
ev = feat[["y", "future_rev"]].copy()
ev["prob"] = oof_lgb
ev = ev.sort_values("prob", ascending=False).reset_index()
N = len(ev)
base = ev["y"].mean()
tot_gmv = ev["future_rev"].sum()
rows = []
for k in (0.05, 0.10, 0.20, 0.30):
    n = int(N * k)
    sub = ev.head(n)
    hits = int(sub["y"].sum())
    rows.append({"名单": f"Top{int(k*100)}%", "人数": n, "命中复购": hits, "覆盖率": round(hits / ev["y"].sum(), 3),
                 "精准率": round(hits / n, 3), "Lift": round((hits / n) / base, 2),
                 "名单未来90天GMV(£)": round(float(sub["future_rev"].sum())), "占90天GMV": round(float(sub["future_rev"].sum() / tot_gmv), 3)})
eff = pd.DataFrame(rows)
print("OOF 概率排序名单（全量 5,016 人，基准复购率 %.1f%%）:" % (base * 100))
print(eff.to_string(index=False))
print(f"\n全量盲发基线：5,016 人、命中 1,711、精准率 34.1%、Lift 1.00；Top10% 名单同预算下捕获复购客户数为随机投放的 {eff.loc[1, 'Lift']:.2f} 倍")
print(f"未来 90 天总 GMV £{tot_gmv/1e4:.1f} 万；Top10% 名单（501 人）贡献 £{eff.loc[1, '名单未来90天GMV(£)']/1e4:.1f} 万（{eff.loc[1, '占90天GMV']*100:.1f}%），人均 £{eff.loc[1, '名单未来90天GMV(£)']/eff.loc[1, '人数']:,.0f}")

# 累计增益曲线
ev2 = ev.sort_values("prob", ascending=False)
cum_hits = ev2["y"].cumsum().values / ev2["y"].sum()
xs = np.arange(1, N + 1) / N
fig, ax = plt.subplots(figsize=(6.8, 4.6))
ax.plot(np.r_[0, xs] * 100, np.r_[0, cum_hits] * 100, color=PALETTE[0], lw=2.2, label="模型排序")
ax.plot([0, 100], [0, 100], ls="--", color="#94A3B8", lw=1.2, label="随机")
for k in (10, 20):
    n = int(N * k / 100)
    ax.scatter([k], [cum_hits[n - 1] * 100], color=PALETTE[3], zorder=5)
    ax.annotate(f"Top{k}% → 捕获 {cum_hits[n-1]*100:.1f}%（Lift {eff.loc[1 if k==10 else 2, 'Lift']:.2f}×）", (k, cum_hits[n - 1] * 100),
                textcoords="offset points", xytext=(8, -10), fontsize=8)
ax.set_xlabel("按预测概率降序的客户占比 %"); ax.set_ylabel("累计捕获复购客户 %")
ax.set_title("OOF 累计增益曲线（5 折交叉验证）"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "08_累计增益曲线.png", dpi=160, bbox_inches="tight")

fig_lift = go.Figure()
step = max(1, N // 200)
fig_lift.add_trace(go.Scatter(x=(np.r_[0, xs] * 100)[::step].round(1).tolist(), y=(np.r_[0, cum_hits] * 100)[::step].round(1).tolist(),
                              mode="lines", name="模型排序", line=dict(color=PALETTE[0], width=3)))
fig_lift.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="随机", line=dict(color="#94A3B8", dash="dash")))
fig_lift.update_layout(title="OOF 累计增益曲线：Top10% 名单捕获 26.5% 的复购客户（Lift 2.65×）", template="plotly_white",
                       xaxis=dict(title="客户占比 %"), yaxis=dict(title="累计捕获复购客户 %"))
DASH.append(fig_lift)

M["名单效率"] = {"OOF_AUC": round(float(roc_auc_score(y, oof_lgb)), 4), "基准复购率": round(float(base), 4),
                "分档": rows, "未来90天GMV总额": round(float(tot_gmv), 2)}

# %% [markdown]
# # 三、结论与行动清单
#
# **业务结论**
# 1. **大盘**：有效销售 £1,737.7 万、36,594 单、5,852 客户、客单价 £475；23 个完整月 CV 30.1%，11 月均值是 2 月的 2.44 倍（礼品旺季），2011 年 1–11 月同比 +0.08% 持平；新客从 3,364 → 1,537（−54.3%），增长完全靠存量复购。
# 2. **结构**：72.4% 的复购客户贡献 96.8% 收入；Top10% 客户贡献 63.9%；RFM「重要价值」21.9% 客户 → 68.2% 收入，「重要价值+重要保持」32.9% → 82.9%。
# 3. **留存**：次月留存 20.4%，第 6 月 16.8%、第 12 月 16.7%；2010 年客户 63.2% 在 2011 年继续购买；相邻订单间隔中位 25 天、82.8% ≤90 天，首购→二购中位 57 天（63.2% 在 90 天内）。
# 4. **流失分水岭**：R≤30 天客户未来 90 天复购率 65.6%，61–90 天 45.2%，121–180 天 26.0%，>365 天 6.2% → **90 天未回购即进入预警池**；截至数据末 R>90 天客户占 50.7%。
# 5. **行动**：① 9–11 月旺季前（8 月底）对「重要保持 + 重要挽留」做专属召回；② 首购后 30/60/90 天三节点触达（首购→二购 51.5% 在 60 天内完成）；③ 对 R 61–120 天客户发限时券，抢在 90 天分水岭前拦截。
#
# **技术结论**
# 1. **数据审计**：1,067,371 → 790,702 行（保留 74.1%）；缺失客户 ID 24.3 万行（22.8%，占正向销售 14.8%）、重复 1.2 万行、取消单 £153 万（有效销售的 8.8%）、非商品科目 4.1% 收入 —— 不处理会直接污染 R/F/M 与复购率。
# 2. **特征与模型**：T0=2011-06-30 快照 29 维 → 80/20 分层 + 5 折 CV；LightGBM 测试集 AUC 0.847 / PR-AUC 0.773 / KS 0.540 / Lift@10% 2.73，优于 LR（0.841）与仅 RFM3 维基线（0.833，+1.3pp）；OOF AUC 0.827。
# 3. **可解释性**：SHAP 首位 recency（0.417），其后为近 180 天订单数（0.236）、近 180 天消费（0.202）、历史件数（0.163）、历史消费额（0.152）；去 recency 后 OOF AUC 0.827 → 0.824（−0.003），R 的信号被近 180 天节奏类特征部分冗余覆盖。
# 4. **名单**：5 折 OOF 概率 Top10%（501 人）命中 453 位复购客户，精准率 90.4%、覆盖率 26.5%、Lift 2.65×；名单未来 90 天贡献 £117.5 万 GMV（占 62.6%），同预算捕获复购客户数是随机投放的 2.65 倍。

# %%
# ===== 保存 metrics + 离线看板 =====
save_metrics(str(ROOT / "metrics.json"), M)
print("metrics saved ->", ROOT / "metrics.json")

cards = kpi_cards([
    ("有效销售额", f"£{mon['销售额'].sum()/1e4:,.0f} 万", PALETTE[0]),
    ("客户数", f"{len(cust):,}", PALETTE[0]),
    ("订单数", f"{mon['订单数'].sum():,.0f}", PALETTE[0]),
    ("客单价", f"£{orders.order_amount.sum()/orders.invoice.nunique():,.0f}", PALETTE[0]),
    ("复购客户占比", pct(rep.mean()), PALETTE[2]),
    ("Top10% 客户收入", pct(conc["Top10%"]), PALETTE[1]),
    ("次月留存", pct(avg_ret[1]), PALETTE[2]),
    ("R>90 天占比", pct((rec_end > 90).mean()), PALETTE[3]),
    ("LightGBM AUC", f"{mdf.loc[2, 'AUC']:.3f}", PALETTE[0]),
    ("Top10% 精准率", pct(eff.loc[1, '精准率']), PALETTE[4]),
    ("Lift@10%", f"{eff.loc[1, 'Lift']:.2f}×", PALETTE[4]),
])
dash_path = ROOT / "dashboard.html"
plotly_dashboard(DASH, "电商客户复购与留存分析看板 · UCI Online Retail II 真实交易（1,067,371 行）",
                 "数据：UCI Machine Learning Repository Online Retail II（英国线上礼品零售商 2009-12-01 ~ 2011-12-09 真实交易，非模拟）| 模块：月度大盘 · 客户集中度 · RFM 八分层 · Cohort 留存 · 复购间隔 · 流失分水岭 · 复购预测 · SHAP · 名单增益 | 生成：02_analysis.py",
                 str(dash_path), cards)
print("DASHBOARD ->", dash_path)
print("figures ->", sorted(p.name for p in FIG.glob("*.png")))