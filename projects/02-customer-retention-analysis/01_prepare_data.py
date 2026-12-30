# -*- coding: utf-8 -*-
"""
电商客户复购与留存分析 · 01 数据准备
输入: data/online_retail_II.xlsx —— UCI Machine Learning Repository, "Online Retail II" (ID 502)
      英国线上礼品零售商 2009-12-01 ~ 2011-12-09 真实交易流水, 两个 sheet 共 1,067,371 行 × 8 列
      (首次运行会转存 data/online_retail_ii_raw.parquet, 之后直接读 parquet)
输出: data/online_retail_ii_clean.parquet   行级有效销售明细（有客户 ID、非取消、数量>0、价格>0、去重、商品编码）
      data/orders_clean.parquet             发票级订单表
      data/customer_rfm.parquet             客户级 RFM 宽表（含 R/F/M 五档打分与八分层）
      data/cancel_clean.parquet             取消单（C 发票）明细, 供审计/退货分析
      data/qa_report.json                   数据质量与清洗漏斗报告
运行: python 01_prepare_data.py
"""
import sys
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent

import numpy as np
import pandas as pd

DATA = ROOT / "data"
SNAP_DATE = pd.Timestamp("2011-12-10")  # 数据最后一天 2011-12-09 的次日, 作为 R 值计算基准
COLS = ["invoice", "stock_code", "description", "quantity", "invoice_date",
        "price", "customer_id", "country", "sheet"]


def load_raw():
    """读原始 parquet; 若无则从官方 xlsx 生成（统一字符串列类型, 避免 parquet 类型冲突）"""
    raw_pq = DATA / "online_retail_ii_raw.parquet"
    if raw_pq.exists():
        return pd.read_parquet(raw_pq)
    xl = pd.ExcelFile(DATA / "online_retail_II.xlsx", engine="openpyxl")
    a = xl.parse("Year 2009-2010"); a["sheet"] = "2009-2010"
    b = xl.parse("Year 2010-2011"); b["sheet"] = "2010-2011"
    df = pd.concat([a, b], ignore_index=True)
    df.columns = COLS
    for c in ["invoice", "stock_code", "description"]:
        df[c] = df[c].astype(str)
    df["customer_id"] = df["customer_id"].astype("Int64")
    df.to_parquet(raw_pq, index=False)
    return df


def rfm_segment(r):
    """经典 RFM 八分层: R/F/M 分数 >=4 记为「高」, 否则为「低」"""
    hi = lambda s: s >= 4
    if hi(r.R_score) and hi(r.F_score) and hi(r.M_score):
        return "重要价值"
    if (not hi(r.R_score)) and hi(r.F_score) and hi(r.M_score):
        return "重要保持"
    if hi(r.R_score) and (not hi(r.F_score)) and hi(r.M_score):
        return "重要发展"
    if (not hi(r.R_score)) and (not hi(r.F_score)) and hi(r.M_score):
        return "重要挽留"
    if hi(r.R_score) and hi(r.F_score) and (not hi(r.M_score)):
        return "一般价值"
    if (not hi(r.R_score)) and hi(r.F_score) and (not hi(r.M_score)):
        return "一般保持"
    if hi(r.R_score) and (not hi(r.F_score)) and (not hi(r.M_score)):
        return "一般发展"
    return "一般挽留"


raw = load_raw()
assert list(raw.columns) == COLS, raw.columns.tolist()
raw["line_amt"] = raw["quantity"] * raw["price"]
qt = {}

# ---------- 1. 数据概况 ----------
qt["数据概况"] = {
    "来源": "UCI Machine Learning Repository, Online Retail II (ID 502)",
    "原始行数": int(len(raw)),
    "字段数": 8,
    "日期范围": [str(raw.invoice_date.min()), str(raw.invoice_date.max())],
    "唯一发票数": int(raw.invoice.nunique()),
    "唯一商品编码数": int(raw.stock_code.nunique()),
    "有客户ID的客户数": int(raw.customer_id.nunique()),
    "国家/地区数": int(raw.country.nunique()),
    "是否含Unspecified国家": bool((raw.country == "Unspecified").any()),
}

# ---------- 2. 字段缺失 / 质量异常 ----------
c_mask = raw["invoice"].str.startswith("C")
pos_mask = raw["quantity"] > 0
qt["字段缺失"] = {
    "description_缺失行": int(raw.description.isna().sum()),
    "customer_id_缺失行": int(raw.customer_id.isna().sum()),
    "customer_id_缺失占比": round(float(raw.customer_id.isna().mean()), 4),
    "缺customer_id且数量>0的销售额占比": round(
        float(raw.loc[raw.customer_id.isna() & pos_mask, "line_amt"].sum() / raw.loc[pos_mask, "line_amt"].sum()), 4),
}
qt["质量异常"] = {
    "整行重复_行": int(raw.duplicated().sum()),
    "整行重复_占比": round(float(raw.duplicated().mean()), 4),
    "取消单C发票_行": int(c_mask.sum()),
    "取消单C发票_行占比": round(float(c_mask.mean()), 4),
    "取消单C发票_发票数": int(raw.loc[c_mask, "invoice"].nunique()),
    "取消单金额_abs": round(float(abs(raw.loc[c_mask, "line_amt"].sum())), 2),
    "非取消负数量_行": int(((~c_mask) & (raw.quantity < 0)).sum()),
    "零价格_行": int((raw.price == 0).sum()),
    "负价格_行": int((raw.price < 0).sum()),
    "非商品类科目收入占比": round(
        float(raw.loc[~raw.stock_code.str.match(r"^\d") & pos_mask & (raw.price > 0), "line_amt"].sum()
              / raw.loc[pos_mask & (raw.price > 0), "line_amt"].sum()), 4),
}
qt["国家Top8_行数"] = raw.country.value_counts().head(8).to_dict()

# ---------- 3. 清洗漏斗 ----------
funnel = [("原始数据", int(len(raw)), 0)]
d = raw.drop_duplicates()
funnel.append(("去除整行重复", int(len(d)), int(len(raw) - len(d))))
cm = d["invoice"].str.startswith("C")
funnel.append(("剔除取消单(C发票)", int((~cm).sum()), int(cm.sum())))
d = d[~cm]
m1 = d["quantity"] <= 0
funnel.append(("剔除数量<=0", int((~m1).sum()), int(m1.sum())))
d = d[~m1]
m2 = d["price"] <= 0
funnel.append(("剔除价格<=0", int((~m2).sum()), int(m2.sum())))
d = d[~m2]
m3 = d["customer_id"].isna()
funnel.append(("剔除缺失客户ID", int((~m3).sum()), int(m3.sum())))
d = d[~m3]
m4 = ~d["stock_code"].str.match(r"^\d")
funnel.append(("剔除非商品类科目", int((~m4).sum()), int(m4.sum())))
d = d[~m4].copy()
d["customer_id"] = d["customer_id"].astype(int)
d["ym"] = d["invoice_date"].dt.strftime("%Y-%m")
qt["清洗漏斗"] = [{"步骤": s, "剩余行数": r, "剔除行数": x} for s, r, x in funnel]

# ---------- 4. 有效销售明细 / 取消单明细 ----------
clean = d[["invoice", "stock_code", "description", "quantity", "invoice_date", "price",
           "customer_id", "country", "line_amt", "ym"]].copy()
clean.to_parquet(DATA / "online_retail_ii_clean.parquet", index=False)

cancel = raw.drop_duplicates()
cancel = cancel[cancel["invoice"].str.startswith("C")].copy()
cancel["customer_id"] = pd.to_numeric(cancel["customer_id"], errors="coerce")
qt["取消单_有客户ID金额占比"] = round(
    float(abs(cancel.loc[cancel.customer_id.notna(), "line_amt"].sum()) / abs(cancel["line_amt"].sum())), 4)
cancel_clean = cancel[cancel.customer_id.notna()][
    ["invoice", "stock_code", "quantity", "invoice_date", "price", "customer_id", "country", "line_amt"]].copy()
cancel_clean["customer_id"] = cancel_clean["customer_id"].astype(int)
cancel_clean.to_parquet(DATA / "cancel_clean.parquet", index=False)

# ---------- 5. 发票级订单表 ----------
orders = (clean.groupby("invoice")
          .agg(customer_id=("customer_id", "first"), order_date=("invoice_date", "min"), ym=("ym", "first"),
               n_lines=("stock_code", "size"), n_skus=("stock_code", "nunique"),
               total_qty=("quantity", "sum"), order_amount=("line_amt", "sum"), country=("country", "first"))
          .reset_index())
assert orders.groupby("invoice")["customer_id"].nunique().max() == 1
orders.to_parquet(DATA / "orders_clean.parquet", index=False)

# ---------- 6. 客户级 RFM 宽表 + 八分层 ----------
cust = (orders.groupby("customer_id")
        .agg(first_order=("order_date", "min"), last_order=("order_date", "max"),
             n_orders=("invoice", "count"), total_rev=("order_amount", "sum"),
             total_qty=("total_qty", "sum"), avg_order_value=("order_amount", "mean"),
             country=("country", "first"))
        .reset_index())
cust["recency_days"] = (SNAP_DATE - cust["last_order"].dt.normalize()).dt.days
cust["n_skus"] = clean.groupby("customer_id")["stock_code"].nunique().values
cust["n_countries"] = clean.groupby("customer_id")["country"].nunique().values
cust["R_score"] = pd.qcut(cust["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
cust["F_score"] = pd.qcut(cust["n_orders"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
cust["M_score"] = pd.qcut(cust["total_rev"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
cust["segment"] = cust.apply(rfm_segment, axis=1)
cust.to_parquet(DATA / "customer_rfm.parquet", index=False)

# ---------- 7. 清洗后概况 ----------
qt["清洗后"] = {
    "明细行数": int(len(clean)),
    "客户数": int(clean.customer_id.nunique()),
    "订单数_发票": int(clean.invoice.nunique()),
    "有效销售额_GBP": round(float(clean.line_amt.sum()), 2),
    "商品编码数": int(clean.stock_code.nunique()),
    "国家数": int(clean.country.nunique()),
    "日期范围": [str(clean.invoice_date.min()), str(clean.invoice_date.max())],
    "客单价_GBP": round(float(clean.line_amt.sum() / clean.invoice.nunique()), 2),
    "ARPU_GBP": round(float(clean.line_amt.sum() / clean.customer_id.nunique()), 2),
    "取消金额占有效销售额": round(float(abs(cancel["line_amt"].sum()) / clean.line_amt.sum()), 4),
    "复购客户占比": round(float((cust.n_orders >= 2).mean()), 4),
    "RFM分层人数": cust.segment.value_counts().to_dict(),
}
with open(DATA / "qa_report.json", "w", encoding="utf-8") as f:
    json.dump(qt, f, ensure_ascii=False, indent=2, default=str)

print("清洗漏斗:")
for s, r, x in funnel:
    print(f"  {s:<14} 剩余 {r:>9,}  剔除 {x:>7,}")
print("\n清洗后:", json.dumps(qt["清洗后"], ensure_ascii=False, default=str))
print("\nRFM 分层:")
print(cust.groupby("segment").agg(人数=("customer_id", "size"), 收入=("total_rev", "sum"),
                                  平均R=("recency_days", "mean"), 平均F=("n_orders", "mean")).round(1).to_string())
print("\n输出 ->", [p.name for p in sorted(DATA.glob("*clean*")) + [DATA / "customer_rfm.parquet", DATA / "qa_report.json"]])