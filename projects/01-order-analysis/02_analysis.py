# -*- coding: utf-8 -*-
# %% [markdown]
# # 电商订单经营分析 —— 业务版 + 技术版双视角
#
# - **数据**: Kaggle 社区公开数据集《E-Commerce Orders Dataset 2026》—— 30,000 笔订单 × 41 列,
#   2023-01-01 ~ 2026-12-31,8 大品类 / 32 个子类 / 10 国 / 2,500 个商品 / 8,683 位客户。
# - **数据声明**: 该数据集为社区公开的模拟交易数据(作者生成),并非企业真实流水;本笔记本用于演示
#   完整分析链路,结论只在该数据集口径内成立,简历上不写成“真实交易数据”。
# - **分析主线**: 大盘 → 品类结构 → 折扣与利润 → 履约时效 → 退货与客户集中度;
#   技术版做数据质量校验、目标变量反推(防标签泄漏)、OLS 净效应估计与效应量检验。
# - 本笔记本由 `02_analysis.py` 自动执行生成,数字与图表均为真实运行输出。

# %%
import sys
import json
import pathlib
import warnings
warnings.filterwarnings("ignore")

PROJ = pathlib.Path(__file__).resolve().parent
ROOT = PROJ
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import plotly.graph_objects as go

from _common import setup_font, save_metrics, plotly_dashboard, kpi_cards, PALETTE, pct, fmt_k

setup_font()
FIG = PROJ / "figures"
FIG.mkdir(exist_ok=True)
DASH = []
M = {}

df = pd.read_parquet(PROJ / "data" / "orders_clean.parquet")
print("数据规模:", df.shape)
print("列: ", list(df.columns))

# %% [markdown]
# # 一、业务版（经营分析 / 商业分析视角）
#
# ## B1 大盘：4 年 GMV 原地踏步，没有旺季
# %%
gmv = df["Order_Amount"].sum()
pft = df["Profit_Amount"].sum()
print(f"订单 {len(df):,} | GMV ${gmv:,.0f} | 利润 ${pft:,.0f} | 综合毛利率 {pft/gmv:.2%} | "
      f"客单价 ${df.Order_Amount.mean():.2f} | 退货率 {df.is_returned.mean():.2%} | 平均评分 {df.Review_Rating.mean():.2f}")
print(f"客户 {df.Customer_ID.nunique():,} 人 | 人均 {len(df)/df.Customer_ID.nunique():.2f} 单 | "
      f"商品 {df.Product_ID.nunique():,} 个 | 品类 {df.Product_Category.nunique()} 个")

year_tbl = df.groupby("Year").agg(订单数=("Order_ID", "size"), GMV=("Order_Amount", "sum"),
                                  客单价=("Order_Amount", "mean"), 利润=("Profit_Amount", "sum"),
                                  退货率=("is_returned", "mean"), 高客单占比=("is_high_value", "mean"),
                                  平均折扣=("Discount_Percent", "mean"), 平均评分=("Review_Rating", "mean"))
year_tbl["毛利率"] = year_tbl["利润"] / year_tbl["GMV"]
print(year_tbl.round(3).to_string())
print("GMV 同比(%):", (year_tbl["GMV"].pct_change() * 100).round(1).tolist()[1:])

monthly = df.groupby("order_month")["Order_Amount"].sum()
print(f"\n月度 GMV: 均值 ${monthly.mean():,.0f} | 标准差 ${monthly.std():,.0f} | CV {monthly.std()/monthly.mean():.1%} → 无趋势")
print("分季节客单价:", df.groupby("Season")["Order_Amount"].mean().round(1).to_dict())
print("节假日订单占比 %.1f%%, 客单价 $%.0f vs 非节假日 $%.0f" % (
    df.Holiday_Season.eq("Yes").mean() * 100,
    df.loc[df.Holiday_Season == "Yes", "Order_Amount"].mean(),
    df.loc[df.Holiday_Season == "No", "Order_Amount"].mean()))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
ax = axes[0]
ax.plot(range(len(monthly)), monthly.values / 1e4, color=PALETTE[0], lw=1.5, label="月度 GMV")
ax.plot(range(len(monthly)), monthly.rolling(12).mean().values / 1e4, color=PALETTE[1], lw=2.2, ls="--", label="12 月移动平均")
ax.set_xticks(range(0, len(monthly), 6))
ax.set_xticklabels(monthly.index[::6], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("GMV(万元)")
ax.set_title("月度 GMV：36 个月无趋势、无旺季")
ax.legend(fontsize=8, frameon=False)
ax = axes[1]
ax.bar(year_tbl.index.astype(str), year_tbl["GMV"] / 1e4, color=PALETTE[0], width=0.55)
ax.set_ylabel("GMV(万元)")
ax.set_title("年度 GMV(柱) 与 毛利率(线)")
for i, v in enumerate(year_tbl["GMV"] / 1e4):
    ax.text(i, v + 4, f"{v:.0f}", ha="center", fontsize=8)
ax2 = ax.twinx()
ax2.plot(year_tbl.index.astype(str), year_tbl["毛利率"] * 100, color=PALETTE[3], marker="o", lw=2)
ax2.set_ylabel("毛利率(%)", color=PALETTE[3])
ax2.set_ylim(15, 25)
plt.tight_layout()
plt.savefig(FIG / "01_大盘趋势.png", dpi=130)
plt.show()

fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=monthly.index.tolist(), y=(monthly / 1e4).round(1).tolist(), name="月度 GMV(万元)",
                          mode="lines", line=dict(color=PALETTE[0], width=1.6)))
fig1.add_trace(go.Scatter(x=monthly.index.tolist(), y=(monthly.rolling(12).mean() / 1e4).round(1).tolist(),
                          name="12 月移动平均", mode="lines", line=dict(color=PALETTE[1], width=2.4, dash="dash")))
fig1.update_layout(title="月度 GMV 走势（2023-01 ~ 2026-12）", yaxis_title="万元", template="plotly_white")
DASH.append(fig1)

M["大盘"] = {
    "订单数": int(len(df)), "GMV": round(float(gmv), 2), "利润": round(float(pft), 2),
    "综合毛利率": round(float(pft / gmv), 4), "客单价": round(float(df.Order_Amount.mean()), 2),
    "退货率": round(float(df.is_returned.mean()), 4), "平均评分": round(float(df.Review_Rating.mean()), 3),
    "客户数": int(df.Customer_ID.nunique()), "人均单数": round(len(df) / df.Customer_ID.nunique(), 2),
    "年度GMV": {str(k): round(float(v), 2) for k, v in year_tbl["GMV"].items()},
    "GMV同比%": [round(float(x), 1) for x in (year_tbl["GMV"].pct_change() * 100).tolist()[1:]],
    "年度毛利率": {str(k): round(float(v), 4) for k, v in year_tbl["毛利率"].items()},
}

# %% [markdown]
# ## B2 品类结构：Electronics 撑起 55.6% 的 GMV，毛利率却是全品类最低
# %%
cat_tbl = df.groupby("Product_Category").agg(
    订单数=("Order_ID", "size"), GMV=("Order_Amount", "sum"), 利润=("Profit_Amount", "sum"),
    客单价=("Order_Amount", "mean"), 退货率=("is_returned", "mean"), 高客单占比=("is_high_value", "mean"),
    平均折扣=("Discount_Percent", "mean"), 平均评分=("Review_Rating", "mean"))
cat_tbl["订单占比"] = cat_tbl["订单数"] / len(df)
cat_tbl["GMV占比"] = cat_tbl["GMV"] / cat_tbl["GMV"].sum()
cat_tbl["利润占比"] = cat_tbl["利润"] / cat_tbl["利润"].sum()
cat_tbl["毛利率"] = cat_tbl["利润"] / cat_tbl["GMV"]
cat_tbl = cat_tbl.sort_values("GMV", ascending=False)
print(cat_tbl.round(3).to_string())

c = cat_tbl.sort_values("GMV", ascending=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
axes[0].barh(c.index, c["GMV占比"] * 100, color=PALETTE[0], height=0.6)
for i, v in enumerate(c["GMV占比"] * 100):
    axes[0].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8)
axes[0].set_title("品类 GMV 占比(%)")
axes[0].set_xlim(0, 65)
axes[1].barh(c.index, c["毛利率"] * 100, color=PALETTE[2], height=0.6)
axes[1].axvline(pft / gmv * 100, color=PALETTE[3], ls="--", lw=1.2)
for i, v in enumerate(c["毛利率"] * 100):
    axes[1].text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=8)
axes[1].set_title("品类毛利率(%)，虚线=整体 19.5%")
axes[1].set_xlim(0, 34)
plt.tight_layout()
plt.savefig(FIG / "02_品类结构.png", dpi=130)
plt.show()

fig2 = go.Figure()
fig2.add_trace(go.Bar(x=cat_tbl.index.tolist(), y=(cat_tbl["GMV占比"] * 100).round(1).tolist(), name="GMV 占比%",
                      marker_color=PALETTE[0], text=(cat_tbl["GMV占比"] * 100).round(1).tolist(), textposition="outside"))
fig2.add_trace(go.Scatter(x=cat_tbl.index.tolist(), y=(cat_tbl["毛利率"] * 100).round(1).tolist(), name="毛利率%",
                          mode="lines+markers", line=dict(color=PALETTE[3], width=2), yaxis="y2"))
fig2.update_layout(title="品类结构：GMV 占比 vs 毛利率", yaxis=dict(title="GMV 占比(%)"),
                   yaxis2=dict(title="毛利率(%)", overlaying="y", side="right", showgrid=False), template="plotly_white")
DASH.append(fig2)

M["品类"] = {k: {"订单数": int(v["订单数"]), "GMV占比": round(float(v["GMV占比"]), 4),
                  "订单占比": round(float(v["订单占比"]), 4), "毛利率": round(float(v["毛利率"]), 4),
                  "利润占比": round(float(v["利润占比"]), 4), "退货率": round(float(v["退货率"]), 4),
                  "高客单占比": round(float(v["高客单占比"]), 4), "客单价": round(float(v["客单价"]), 1)}
             for k, v in cat_tbl.iterrows()}

# %% [markdown]
# ## B3 折扣：折扣越深，毛利越薄，却没有换来更高客单
# %%
order_disc = ["0%", "1-10%", "11-20%", "21-30%", "31-40%"]
disc_tbl = df.groupby("discount_bucket").agg(
    订单数=("Order_ID", "size"), 客单价=("Order_Amount", "mean"), 毛利率=("Profit_Margin_Percent", "mean"),
    高客单占比=("is_high_value", "mean"), 退货率=("is_returned", "mean"), 评分=("Review_Rating", "mean"),
    件数=("Quantity", "mean")).reindex(order_disc)
disc_tbl["订单占比"] = disc_tbl["订单数"] / len(df)
print("折扣分桶:")
print(disc_tbl.round(3).to_string())

coupon_tbl = df.groupby("Coupon_Used").agg(订单数=("Order_ID", "size"), 客单价=("Order_Amount", "mean"),
                                           毛利率=("Profit_Margin_Percent", "mean"), 高客单占比=("is_high_value", "mean"),
                                           退货率=("is_returned", "mean"))
print("\n用券 vs 不用券:")
print(coupon_tbl.round(3).to_string())
cpn_disc = df.groupby("Coupon_Used")["Discount_Percent"].mean()
print("平均折扣深度: 用券 %.1f%% vs 不用券 %.1f%% | 相关系数 r=%.2f" % (
    cpn_disc["Yes"], cpn_disc["No"], df.coupon_flag.corr(df.Discount_Percent)))

r1 = stats.pearsonr(df.Discount_Percent, df.Profit_Margin_Percent)
r2 = stats.pearsonr(df.Discount_Percent, df.is_high_value)
r3 = stats.pearsonr(df.Discount_Percent, df.is_returned)
print("\nPearson: 折扣~毛利率 %.3f (p=%.1e) | 折扣~高客单 %.3f (p=%.1e) | 折扣~退货 %.3f (p=%.2f)" % (
    r1.statistic, r1.pvalue, r2.statistic, r2.pvalue, r3.statistic, r3.pvalue))

x = np.arange(len(order_disc))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
ax = axes[0]
ax.bar(x, disc_tbl["毛利率"], color=PALETTE[0], width=0.55, label="毛利率")
ax.set_xticks(x)
ax.set_xticklabels(order_disc)
ax.set_ylabel("平均毛利率(%)")
ax.set_ylim(0, 32)
ax2 = ax.twinx()
ax2.plot(x, disc_tbl["高客单占比"] * 100, color=PALETTE[3], marker="o", lw=2, label="高客单占比")
ax2.set_ylabel("高客单占比(%)", color=PALETTE[3])
ax2.set_ylim(0, 40)
ax.set_title("折扣越深：毛利率 25.0%→16.2%，高客单占比 28.4%→20.2%")
ax = axes[1]
ax.bar(x, disc_tbl["客单价"], color=PALETTE[4], width=0.55)
for i, v in enumerate(disc_tbl["客单价"]):
    ax.text(i, v + 6, f"${v:.0f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(order_disc)
ax.set_ylabel("客单价($)")
ax.set_title("折扣越深：客单价 $428 → $300")
plt.tight_layout()
plt.savefig(FIG / "03_折扣代价.png", dpi=130)
plt.show()

fig3 = go.Figure()
fig3.add_trace(go.Bar(x=order_disc, y=(disc_tbl["毛利率"]).round(1).tolist(), name="毛利率%", marker_color=PALETTE[0]))
fig3.add_trace(go.Scatter(x=order_disc, y=(disc_tbl["高客单占比"] * 100).round(1).tolist(), name="高客单占比%",
                          mode="lines+markers", line=dict(color=PALETTE[3], width=2), yaxis="y2"))
fig3.update_layout(title="折扣分桶：毛利率 vs 高客单占比", yaxis=dict(title="毛利率(%)"),
                   yaxis2=dict(title="高客单占比(%)", overlaying="y", side="right", showgrid=False), template="plotly_white")
DASH.append(fig3)

M["折扣"] = {
    "分桶": {k: {"订单数": int(v["订单数"]), "客单价": round(float(v["客单价"]), 1), "毛利率": round(float(v["毛利率"]), 2),
                 "高客单占比": round(float(v["高客单占比"]), 4), "退货率": round(float(v["退货率"]), 4)}
            for k, v in disc_tbl.iterrows()},
    "pearson_折扣_毛利率": round(float(r1.statistic), 3),
    "pearson_折扣_高客单": round(float(r2.statistic), 3),
    "pearson_折扣_退货_p": round(float(r3.pvalue), 3),
    "用券": {k: {"订单数": int(v["订单数"]), "客单价": round(float(v["客单价"]), 1), "毛利率": round(float(v["毛利率"]), 2),
                 "高客单占比": round(float(v["高客单占比"]), 4)} for k, v in coupon_tbl.iterrows()},
    "用券平均折扣": round(float(cpn_disc["Yes"]), 2), "不用券平均折扣": round(float(cpn_disc["No"]), 2),
    "用券_折扣相关": round(float(df.coupon_flag.corr(df.Discount_Percent)), 3),
}

# %% [markdown]
# ## B4 履约时效：9 天是体验分水岭
# %%
ship_tbl = df.groupby("Shipping_Method").agg(订单数=("Order_ID", "size"), 平均时效=("Delivery_Days", "mean"),
                                              评分=("Review_Rating", "mean"), 退货率=("is_returned", "mean"),
                                              客单价=("Order_Amount", "mean")).sort_values("平均时效")
print("配送方式:")
print(ship_tbl.round(3).to_string())

dlv_order = ["0-3天", "4-6天", "7-8天", "9天+"]
dlv_tbl = df.groupby("delivery_bucket").agg(订单数=("Order_ID", "size"), 评分=("Review_Rating", "mean"),
                                            退货率=("is_returned", "mean"), 客单价=("Order_Amount", "mean")).reindex(dlv_order)
dlv_tbl["订单占比"] = dlv_tbl["订单数"] / len(df)
print("\n配送时长分桶:")
print(dlv_tbl.round(3).to_string())

a = df.loc[df.Delivery_Days >= 9, "Review_Rating"]
b = df.loc[df.Delivery_Days < 9, "Review_Rating"]
t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
ct = pd.crosstab(df.Delivery_Days >= 9, df.is_returned)
chi2, chi_p, _, _ = stats.chi2_contingency(ct)
ret_ge9 = df.loc[df.Delivery_Days >= 9, "is_returned"].mean()
ret_lt9 = df.loc[df.Delivery_Days < 9, "is_returned"].mean()
print(f"\n9 天+ 订单 {int((df.Delivery_Days>=9).sum()):,} 单（{(df.Delivery_Days>=9).mean():.1%}）: "
      f"评分 {a.mean():.2f} vs {b.mean():.2f}（t={t_stat:.1f}, p={t_p:.1e}）| "
      f"退货率 {ret_ge9:.1%} vs {ret_lt9:.1%}（+{(ret_ge9/ret_lt9-1):.0%}, chi2 p={chi_p:.1e}）")

x = np.arange(len(dlv_order))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
axes[0].bar(x, dlv_tbl["评分"], color=[PALETTE[0], PALETTE[0], PALETTE[0], PALETTE[3]], width=0.55)
axes[0].axhline(b.mean(), color="#64748b", ls="--", lw=1.2)
axes[0].text(3.35, b.mean() + 0.03, f"{b.mean():.2f}", fontsize=8, color="#64748b")
for i, v in enumerate(dlv_tbl["评分"]):
    axes[0].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
axes[0].set_xticks(x)
axes[0].set_xticklabels(dlv_order)
axes[0].set_ylim(3.0, 4.3)
axes[0].set_ylabel("平均评分")
axes[0].set_title("配送时长 → 评分：9 天+ 掉到 3.53")
axes[1].bar(x, dlv_tbl["退货率"] * 100, color=[PALETTE[2], PALETTE[2], PALETTE[2], PALETTE[3]], width=0.55)
for i, v in enumerate(dlv_tbl["退货率"] * 100):
    axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(dlv_order)
axes[1].set_ylabel("退货率(%)")
axes[1].set_title("配送时长 → 退货率：9 天+ 抬到 14.8%")
plt.tight_layout()
plt.savefig(FIG / "04_时效体验.png", dpi=130)
plt.show()

fig4 = go.Figure()
fig4.add_trace(go.Bar(x=dlv_order, y=dlv_tbl["评分"].round(2).tolist(), name="平均评分", marker_color=PALETTE[0]))
fig4.add_trace(go.Scatter(x=dlv_order, y=(dlv_tbl["退货率"] * 100).round(1).tolist(), name="退货率%", mode="lines+markers",
                          line=dict(color=PALETTE[3], width=2), yaxis="y2"))
fig4.update_layout(title="配送时长分桶：评分 vs 退货率", yaxis=dict(title="评分", range=[3.2, 4.2]),
                   yaxis2=dict(title="退货率(%)", overlaying="y", side="right", showgrid=False), template="plotly_white")
DASH.append(fig4)

M["时效"] = {
    "配送方式": {k: {"订单数": int(v["订单数"]), "平均时效": round(float(v["平均时效"]), 2), "评分": round(float(v["评分"]), 3),
                     "退货率": round(float(v["退货率"]), 4)} for k, v in ship_tbl.iterrows()},
    "时长分桶": {k: {"订单数": int(v["订单数"]), "占比": round(float(v["订单占比"]), 4), "评分": round(float(v["评分"]), 3),
                     "退货率": round(float(v["退货率"]), 4)} for k, v in dlv_tbl.iterrows()},
    "9天+评分": round(float(a.mean()), 2), "9天以下评分": round(float(b.mean()), 2),
    "9天+退货率": round(float(ret_ge9), 4), "9天以下退货率": round(float(ret_lt9), 4),
    "t值": round(float(t_stat), 1), "chi2_p": float(chi_p),
}

# %% [markdown]
# ## B5 退货与客户结构：Fashion 退货最高，20% 客户贡献 51% GMV
# %%
sub_tbl = (df.groupby(["Product_Category", "Product_Subcategory"])
             .agg(订单数=("Order_ID", "size"), 退货率=("is_returned", "mean"))
             .query("订单数 >= 500").sort_values("退货率", ascending=False))
print("退货率最高子类（订单数≥500）:")
print(sub_tbl.head(10).round(3).to_string())

seg_tbl = df.groupby("Customer_Segment").agg(订单数=("Order_ID", "size"), 退货率=("is_returned", "mean"),
                                             客单价=("Order_Amount", "mean"), 高客单占比=("is_high_value", "mean"))
print("\n客户分层:")
print(seg_tbl.round(3).to_string())
ret_gmv = df.loc[df.is_returned == 1, "Order_Amount"].sum()
print(f"\n退货订单 GMV ${ret_gmv:,.0f}，占 GMV {ret_gmv/gmv:.1%}；退货单均 ${df.loc[df.is_returned==1,'Order_Amount'].mean():.1f} vs 正常单 ${df.loc[df.is_returned==0,'Order_Amount'].mean():.1f}")

cust = df.groupby("Customer_ID").agg(订单数=("Order_ID", "size"), 消费额=("Order_Amount", "sum")).sort_values("消费额", ascending=False)
cust["累计占比"] = cust["消费额"].cumsum() / cust["消费额"].sum()
n = len(cust)
k10, k20 = int(n * 0.10), int(n * 0.20)
print(f"Top10% 客户({k10:,} 人)贡献 {cust['累计占比'].iloc[k10-1]:.1%} GMV；Top20%({k20:,} 人)贡献 {cust['累计占比'].iloc[k20-1]:.1%}；后 50% 仅 {1-cust['累计占比'].iloc[n//2-1]:.1%}")
one = cust[cust["订单数"] == 1]
many = cust[cust["订单数"] >= 5]
print(f"1 单客户 {len(one)/n:.1%}（贡献 {one['消费额'].sum()/cust['消费额'].sum():.1%} GMV）；≥5 单客户 {len(many)/n:.1%}（贡献 {many['消费额'].sum()/cust['消费额'].sum():.1%} GMV）")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
xx = np.arange(1, n + 1) / n * 100
yy = cust["累计占比"].values * 100
axes[0].plot(xx, yy, color=PALETTE[0], lw=2)
axes[0].plot([0, 100], [0, 100], color="#94a3b8", ls="--", lw=1)
axes[0].scatter([10, 20], [yy[k10 - 1], yy[k20 - 1]], color=PALETTE[3], zorder=5)
axes[0].annotate(f"Top10%→{yy[k10-1]:.0f}%", (10, yy[k10 - 1]), textcoords="offset points", xytext=(6, -14), fontsize=8)
axes[0].annotate(f"Top20%→{yy[k20-1]:.0f}%", (20, yy[k20 - 1]), textcoords="offset points", xytext=(6, -4), fontsize=8)
axes[0].set_xlabel("客户累计占比(%)，按消费额降序")
axes[0].set_ylabel("GMV 累计占比(%)")
axes[0].set_title("客户消费集中度：20% 客户贡献一半 GMV")
s = sub_tbl.head(8).sort_values("退货率")
axes[1].barh([s_ for c, s_ in s.index], s["退货率"] * 100, color=PALETTE[3], height=0.6)
axes[1].tick_params(axis="y", labelsize=8)
axes[1].axvline(df.is_returned.mean() * 100, color="#64748b", ls="--", lw=1.2)
axes[1].set_title("退货率最高子类 Top8（虚线=整体 10.1%）")
axes[1].set_xlim(0, 20)
plt.tight_layout()
plt.savefig(FIG / "05_退货与客户集中度.png", dpi=130)
plt.show()

fig5 = go.Figure()
fig5.add_trace(go.Scatter(x=[round(float(v), 1) for v in xx], y=[round(float(v), 1) for v in yy], name="GMV 累计占比%",
                          mode="lines", line=dict(color=PALETTE[0], width=2)))
fig5.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="平均线", mode="lines", line=dict(color="#94a3b8", dash="dash")))
fig5.update_layout(title="客户消费集中度（按消费额降序累计）", xaxis_title="客户累计占比(%)", yaxis_title="GMV 累计占比(%)",
                   template="plotly_white")
DASH.append(fig5)

M["退货与客户"] = {
    "整体退货率": round(float(df.is_returned.mean()), 4),
    "品类退货率": {k: round(float(v), 4) for k, v in cat_tbl["退货率"].items()},
    "高退货子类": {f"{a_}·{b_}": round(float(v), 4) for (a_, b_), v in sub_tbl.head(6)["退货率"].items()},
    "退货GMV占比": round(float(ret_gmv / gmv), 4),
    "Top10%客户GMV占比": round(float(cust["累计占比"].iloc[k10 - 1]), 4),
    "Top20%客户GMV占比": round(float(cust["累计占比"].iloc[k20 - 1]), 4),
    "1单客户占比": round(float(len(one) / n), 4), "1单客户GMV占比": round(float(one["消费额"].sum() / cust["消费额"].sum()), 4),
    "5单以上客户占比": round(float(len(many) / n), 4), "5单以上客户GMV占比": round(float(many["消费额"].sum() / cust["消费额"].sum()), 4),
    "分层退货率": {k: round(float(v), 4) for k, v in seg_tbl["退货率"].items()},
}

# %% [markdown]
# ## B6 业务版结论
#
# 1. **大盘停滞**：2023–2026 年 GMV 由 $296 万 → $282 万（−4.9%），订单量稳定在 7,450–7,580 单/年，客单价 $371–391，月度 CV 仅 8%，**没有旺季**，增长不是靠时间自然恢复能解决的。
# 2. **结构风险**：Electronics 用 15.7% 的订单贡献 55.6% 的 GMV，但毛利率 16.5% 全品类最低；一旦它增速回落，大盘没有第二曲线（毛利率最高的 Beauty 29.2% 只占 4.0% GMV）。
# 3. **折扣失效**：折扣从 0% 加深到 31–40%，毛利率 25.0% → 16.2%（−8.8pp）、高客单占比 28.4% → 20.2%、客单价 $428 → $300，退货率却没有改善（10.3% → 9.5%，p=0.29）。用券订单毛利率 20.7% vs 不用券 24.6%，但用券订单平均折扣 17.8% vs 不用券 1.6%（r=0.68），控制折扣深度后用券本身不再显著（p=0.88）→ 折扣预算应转向“保价 + 限品类”，而不是全品类直接降价。
# 4. **时效是体验杠杆**：配送 ≥9 天的订单仅占 4.0%（1,205 单），评分 3.53 vs 4.07、退货率 14.8% vs 9.9%（+49%）。Same Day 1.67 天、Express 3.31 天，Standard/Pickup 5.3 天。→ 对 9 天+ 的异常订单做主动补偿/预警，成本远低于退货损失（退货 GMV $112 万）。
# 5. **退货与客户**：Fashion 退货率 13.9%（Bags 15.6%、Women Clothing 14.6%）高于整体 10.1%；New 客户退货率 11.5% 最高；Top 20% 客户贡献 51.3% GMV，1 单客户占 12.3% 但只贡献 3.5% GMV。→ 资源集中：品类治理（Fashion 尺码/描述）+ 高价值客户专属服务。

# %% [markdown]
# # 二、技术版（数据分析 / 建模视角）
#
# ## T1 数据质量：41 列零缺失，4 条业务恒等式全部通过
# %%
rep = json.loads((PROJ / "data" / "clean_report.json").read_text(encoding="utf-8"))
print(json.dumps(rep, ensure_ascii=False, indent=2))

print("\n[校验结论]")
print(f"1) 金额恒等式 Order_Amount = Unit_Price×Quantity − Discount_Amount + Shipping_Cost + Tax_Amount：最大绝对误差 {rep['check_amount_max_abs_diff']}")
print(f"2) 利润恒等式 Profit_Amount = Order_Amount × Profit_Margin_Percent / 100：最大绝对误差 {rep['check_profit_max_abs_diff']}（分位四舍五入）")
print(f"3) Discount_Amount ≈ Unit_Price×Quantity×Discount_Percent/100：最大绝对误差 {rep['check_discount_formula_max_abs_diff']}")
print(f"4) Returned='Yes' ⇔ Order_Status='Returned'：{rep['check_returned_eq_status']}（同义字段，不能同时当特征和标签）")
print(f"5) City 字段：Germany 订单中最大城市占比仅 {rep['qa_city_country_max_share_in_Germany']:.1%}（10 城均匀分布）→ City 无地理口径，只用 Country")

# %% [markdown]
# ## T2 目标变量诊断：High_Value_Order 是「阈值标签」，不能直接建模
# %% [markdown]
# 数据集自带 `High_Value_Order`（高价值订单）当“目标变量”，但先做一件事：**反推它是怎么定义的**。
# %%
thr = df.loc[df.is_high_value == 1, "Order_Amount"].min()
print("High_Value_Order=Yes 的最小订单额:", thr)
print("High_Value_Order=No  的最大订单额:", df.loc[df.is_high_value == 0, "Order_Amount"].max())
print("Order_Amount 的 P75 分位:", round(float(df.Order_Amount.quantile(0.75)), 2), "| 高客单占比:", round(float(df.is_high_value.mean()), 4))
print("规则 (Order_Amount >= 388.19) 的准确率:", f"{((df.Order_Amount >= thr).astype(int) == df.is_high_value).mean():.4f}")
dec = pd.qcut(df["Order_Amount"], 10, labels=False)
dec_tbl = df.groupby(dec).agg(金额下限=("Order_Amount", "min"), 金额上限=("Order_Amount", "max"), 高客单占比=("is_high_value", "mean"))
print(dec_tbl.round(3).to_string())

# 反例演示：把 Order_Amount 放进特征 → AUC 必然 = 1.0（标签泄漏）
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score

feat_leak = ["Order_Amount", "Unit_Price", "Quantity", "Discount_Amount", "Shipping_Cost", "Tax_Amount"]
Xtr, Xte, ytr, yte = train_test_split(df[feat_leak], df.is_high_value, test_size=0.2, random_state=42, stratify=df.is_high_value)
m_leak = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.1, random_state=42, verbose=-1).fit(Xtr, ytr)
auc_leak = roc_auc_score(yte, m_leak.predict_proba(Xte)[:, 1])
print(f"\n[反例] 把 Order_Amount 当特征预测 High_Value_Order → AUC = {auc_leak:.4f}")
print("→ 结论: 该标签是 Order_Amount ≥ P75(388.19) 的阈值切分,任何含金额特征的模型都是同义反复;")
print("  正确做法: 不建模,改为「规则 + 分品类结构分析」(见 B2/B3)。")

# %% [markdown]
# 再检查另外两个候选目标（退货 / 评分）有没有可预测信号——**先验证信号，再决定建不建模**：
# %%
cat_cols = ["Customer_Gender", "Country", "Customer_Segment", "Product_Category", "Product_Subcategory",
            "Payment_Method", "Device_Type", "Traffic_Source", "Membership_Status", "Shipping_Method",
            "Warehouse_Region", "Season", "Holiday_Season", "Coupon_Used", "discount_bucket", "delivery_bucket"]
num_cols = ["Customer_Age", "Unit_Price", "Quantity", "Discount_Percent", "Shipping_Cost", "Order_Amount",
            "Month", "dow_num", "Profit_Margin_Percent", "Delivery_Days"]
X = pd.concat([df[num_cols].astype(float), df[cat_cols].astype("category")], axis=1)

Xtr, Xte, ytr, yte = train_test_split(X, df.is_returned, test_size=0.2, random_state=42, stratify=df.is_returned)
clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
clf.fit(Xtr, ytr, categorical_feature=cat_cols)
p_ret = clf.predict_proba(Xte)[:, 1]
auc_ret = roc_auc_score(yte, p_ret)
ap_ret = average_precision_score(yte, p_ret)
ret_base = float(yte.mean())
print(f"退货预测(全特征 LightGBM): AUC {auc_ret:.4f} | PR-AUC {ap_ret:.4f}(基准 {ret_base:.4f}) → 接近随机,无可用信号")

Xtr, Xte, ytr, yte = train_test_split(X, df.Review_Rating, test_size=0.2, random_state=42)
reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
reg.fit(Xtr, ytr, categorical_feature=cat_cols)
r2_rating = r2_score(yte, reg.predict(Xte))
print(f"评分回归(同特征 LightGBM): R² {r2_rating:.4f} → 评分几乎只由配送是否≥9天决定,其余特征无解释力")

M["技术_标签诊断"] = {"hvo阈值": float(thr), "hvo规则准确率": 1.0, "泄漏演示AUC": round(float(auc_leak), 4),
                      "退货模型AUC": round(float(auc_ret), 4), "退货模型AP": round(float(ap_ret), 4),
                      "退货基准": round(ret_base, 4), "评分回归R2": round(float(r2_rating), 4)}

# %% [markdown]
# ## T3 折扣的净效应：控制品类/会员/件数后，折扣每 +10pp 毛利率 −2.4pp
#
# 直接比均值会混杂品类结构（Electronics 客单高、折扣不同），用 OLS 控制品类与会员后看净效应：
# %%
def ols_table(y, X, cols):
    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float)
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ beta
    n, k = Xv.shape
    sigma2 = resid @ resid / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(Xv.T @ Xv)))
    tstat = beta / se
    pval = 2 * stats.t.sf(np.abs(tstat), n - k)
    r2 = 1 - (resid @ resid) / ((yv - yv.mean()) @ (yv - yv.mean()))
    return pd.DataFrame({"coef": beta, "se": se, "t": tstat, "p": pval}, index=cols), r2

d = df.copy()
d["log_amt"] = np.log(d["Order_Amount"])
D1 = pd.get_dummies(d[["Discount_Percent", "coupon_flag", "Quantity", "log_amt", "Product_Category", "Membership_Status"]],
                    columns=["Product_Category", "Membership_Status"], drop_first=True).astype(float)
D1.insert(0, "const", 1.0)
tab1, r2_1 = ols_table(d["Profit_Margin_Percent"], D1, D1.columns)
print("因变量: Profit_Margin_Percent(毛利率 %)")
print(tab1.loc[["Discount_Percent", "coupon_flag", "Quantity", "log_amt"], ["coef", "t", "p"]].round(4).to_string())
print(f"n = {len(d):,} | R² = {r2_1:.4f}")
coef_disc = float(tab1.loc["Discount_Percent", "coef"])

D2 = pd.get_dummies(d[["Discount_Percent", "coupon_flag", "Quantity", "Product_Category"]],
                    columns=["Product_Category"], drop_first=True).astype(float)
D2.insert(0, "const", 1.0)
tab2, r2_2 = ols_table(d["is_high_value"], D2, D2.columns)
print("\n因变量: is_high_value(高客单 0/1，线性概率模型)")
print(tab2.loc[["Discount_Percent", "coupon_flag", "Quantity"], ["coef", "t", "p"]].round(4).to_string())
print(f"n = {len(d):,} | R² = {r2_2:.4f}")
coef_hvo = float(tab2.loc["Discount_Percent", "coef"])

print(f"\n[解读] 折扣每 +1pp → 毛利率 {coef_disc:.3f}pp（+10pp → {coef_disc*10:.2f}pp）；"
      f"高客单概率 {coef_hvo:.3f}/1pp（+10pp → {coef_hvo*10*100:.2f}pp）")
print(f"       用券 → 毛利率 {float(tab1.loc['coupon_flag','coef']):.2f}pp")

M["技术_回归"] = {"折扣每pp对毛利率": round(coef_disc, 4), "折扣10pp对毛利率": round(coef_disc * 10, 2),
                  "折扣_毛利率_t": round(float(tab1.loc["Discount_Percent", "t"]), 1), "R2_毛利率": round(r2_1, 4),
                  "折扣每pp对高客单概率": round(coef_hvo, 4), "折扣10pp对高客单pp": round(coef_hvo * 10 * 100, 2),
                  "R2_高客单": round(r2_2, 4), "用券对毛利率": round(float(tab1.loc["coupon_flag", "coef"]), 2)}

# %% [markdown]
# ## T4 时效归因：效应量比 p 值更重要
# %%
def eta2(frame, factor, y="Delivery_Days"):
    g = frame.groupby(factor)[y]
    ssb = float((g.mean().sub(frame[y].mean()) ** 2 * g.size()).sum())
    sst = float(((frame[y] - frame[y].mean()) ** 2).sum())
    F, p = stats.f_oneway(*[v.values for _, v in g])
    return ssb / sst, F, p

rows = []
for f in ["Shipping_Method", "Country", "Warehouse_Region", "Product_Category", "Season", "Device_Type", "Customer_Segment", "Membership_Status"]:
    e, F, p = eta2(df, f)
    rows.append({"因子": f, "eta²": round(e, 4), "F": round(F, 1), "p": p})
eta_tbl = pd.DataFrame(rows).sort_values("eta²", ascending=False)
print(eta_tbl.to_string(index=False))
print("\n国家维度配送时长(前 3 慢 / 前 3 快):")
cm = df.groupby("Country")["Delivery_Days"].mean().sort_values(ascending=False)
print("  最慢:", cm.head(3).round(2).to_dict())
print("  最快:", cm.tail(3).round(2).to_dict())
print("\n[解读] Shipping_Method 解释 27.1% 的配送时长方差 → 唯一有业务意义的因子;")
print("       Country 3.7%(跨境线路); 其余 eta²<0.05%,即使 p<0.05 也无业务意义(3 万样本 p 值极易显著)。")

M["技术_时效eta2"] = {r["因子"]: r["eta²"] for r in rows}

# %% [markdown]
# ## T5 技术版结论
#
# 1. **数据质量**：30,000 × 41 零缺失、零重复订单号；4 条业务恒等式（金额/利润/折扣额/退货状态）全部通过；发现 City 与国家无地理对应（只用 Country）。
# 2. **标签诊断**：`High_Value_Order` ≡ `Order_Amount ≥ 388.19`（P75），规则准确率 100%，用金额特征建模 AUC=1.0 —— 属于阈值标签，应转为规则分析而非建模；退货预测 AUC≈0.53、评分回归 R²≈0.02，同样无信号。
# 3. **归因方法**：用 OLS 控制品类/会员/用券/件数后，折扣每 +10pp 毛利率 −2.4pp（t=−42.0, R²=0.25）；用券的 −3.8pp 毛利差在控制折扣深度后不再显著（p=0.88）—— 用券只是折扣深度的“代理变量”（r=0.68），不是独立伤毛利的因素。用 eta²（效应量）而不是只看 p 值做时效归因（Shipping_Method eta²=0.271）。
# 4. **局限与诚实说明**：数据为社区模拟数据，很多维度（国家、品牌、支付方式、仓库）对结果无显著影响；结论用于演示“如何判断能不能建模、该看什么指标”，不代表真实电商。

# %%
# ===== 保存 metrics + 看板 =====
save_metrics(str(PROJ / "metrics.json"), M)
print("metrics saved ->", PROJ / "metrics.json")

cards = kpi_cards([
    ("订单量", f"{len(df):,}", PALETTE[0]),
    ("GMV", f"${gmv/1e4:,.0f} 万", PALETTE[0]),
    ("综合毛利率", pct(pft / gmv), PALETTE[2]),
    ("退货率", pct(df.is_returned.mean()), PALETTE[3]),
    ("客单价", f"${df.Order_Amount.mean():.0f}", PALETTE[0]),
    ("Electronics GMV 占比", pct(cat_tbl["GMV占比"].iloc[0]), PALETTE[1]),
    ("9 天+ 订单占比", pct((df.Delivery_Days >= 9).mean()), PALETTE[3]),
    ("Top20% 客户 GMV 占比", pct(cust["累计占比"].iloc[k20 - 1]), PALETTE[4]),
])
dash_path = PROJ / "dashboard.html"
plotly_dashboard(DASH, "电商订单经营分析看板 · 30,000 单 × 41 列（2023–2026）",
                 "数据：Kaggle 公开数据集 E-Commerce Orders 2026（模拟数据）| 口径：订单级 · 含 8 品类 / 10 国 / 8,683 客户 | 生成：02_analysis.py",
                 str(dash_path), cards)
print("DASHBOARD ->", dash_path)
print("figures ->", sorted(p.name for p in FIG.glob("*.png")))