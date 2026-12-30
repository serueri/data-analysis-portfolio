# -*- coding: utf-8 -*-
"""
电商订单经营分析 · 01 数据准备
原始: data/ecommerce_orders_dataset.csv  (30,000 × 41, Kaggle《E-Commerce Orders Dataset 2026》)
输出: data/orders_clean.parquet  +  data/clean_report.json
运行: python 01_prepare_data.py
"""
import sys
import json
import pathlib


import pandas as pd
import numpy as np

PROJ = pathlib.Path(__file__).resolve().parent
RAW = PROJ / "data" / "ecommerce_orders_dataset.csv"
df = pd.read_csv(RAW, low_memory=False)

rep = {"raw_rows": int(len(df)), "raw_cols": int(df.shape[1])}
rep["null_cells"] = int(df.isna().sum().sum())
rep["dup_order_id"] = int(df["Order_ID"].duplicated().sum())
rep["n_order_id"] = int(df["Order_ID"].nunique())
rep["n_customer"] = int(df["Customer_ID"].nunique())
rep["n_product"] = int(df["Product_ID"].nunique())

# ---------- 1. 类型修正 ----------
df["Order_Date"] = pd.to_datetime(df["Order_Date"])
DOW = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
df["dow_num"] = df["Day_Of_Week"].map(DOW)
assert df["dow_num"].notna().all()
assert (df["dow_num"] == df["Order_Date"].dt.dayofweek).all(), "Day_Of_Week 与 Order_Date 不一致"
rep["date_min"] = str(df["Order_Date"].min().date())
rep["date_max"] = str(df["Order_Date"].max().date())
rep["n_days"] = int(df["Order_Date"].nunique())

# ---------- 2. 一致性校验（4 条业务恒等式） ----------
calc_amt = df["Unit_Price"] * df["Quantity"] - df["Discount_Amount"] + df["Shipping_Cost"] + df["Tax_Amount"]
rep["check_amount_max_abs_diff"] = round(float((calc_amt - df["Order_Amount"]).abs().max()), 6)

calc_pft = df["Order_Amount"] * df["Profit_Margin_Percent"] / 100
rep["check_profit_max_abs_diff"] = round(float((calc_pft - df["Profit_Amount"]).abs().max()), 4)

rep["check_returned_eq_status"] = bool(((df["Returned"] == "Yes") == (df["Order_Status"] == "Returned")).all())
hvo_min = float(df.loc[df["High_Value_Order"] == "Yes", "Order_Amount"].min())
rep["check_hvo_threshold"] = hvo_min
rep["check_hvo_rule_accuracy"] = float(((df["Order_Amount"] >= hvo_min).astype(int) == (df["High_Value_Order"] == "Yes").astype(int)).mean())
rep["check_hvo_p75"] = float(df["Order_Amount"].quantile(0.75))

# 折扣金额口径: Discount_Amount ≈ Unit_Price*Quantity*Discount_Percent/100 ?
calc_disc = df["Unit_Price"] * df["Quantity"] * df["Discount_Percent"] / 100
rep["check_discount_formula_max_abs_diff"] = round(float((calc_disc - df["Discount_Amount"]).abs().max()), 4)

# City 字段与国家不匹配（每国订单的 City 近似均匀分布）
city_top_share = (df.loc[df["Country"] == "Germany", "City"].value_counts(normalize=True).max())
rep["qa_city_country_max_share_in_Germany"] = round(float(city_top_share), 4)

# 字段取值范围
rep["range_Customer_Age"] = [int(df["Customer_Age"].min()), int(df["Customer_Age"].max())]
rep["range_Unit_Price"] = [round(float(df["Unit_Price"].min()), 2), round(float(df["Unit_Price"].max()), 2)]
rep["range_Quantity"] = [int(df["Quantity"].min()), int(df["Quantity"].max())]
rep["range_Discount_Percent"] = [int(df["Discount_Percent"].min()), int(df["Discount_Percent"].max())]
rep["range_Delivery_Days"] = [int(df["Delivery_Days"].min()), int(df["Delivery_Days"].max())]
rep["range_Review_Rating"] = [float(df["Review_Rating"].min()), float(df["Review_Rating"].max())]

# ---------- 3. 派生字段 ----------
df["is_returned"] = (df["Returned"] == "Yes").astype(int)
df["is_high_value"] = (df["High_Value_Order"] == "Yes").astype(int)
df["order_month"] = df["Order_Date"].dt.strftime("%Y-%m")
df["discount_bucket"] = pd.cut(df["Discount_Percent"], bins=[-1, 0, 10, 20, 30, 40],
                               labels=["0%", "1-10%", "11-20%", "21-30%", "31-40%"]).astype(str)
df["delivery_bucket"] = pd.cut(df["Delivery_Days"], bins=[-1, 3, 6, 8, 20],
                               labels=["0-3天", "4-6天", "7-8天", "9天+"]).astype(str)
df["coupon_flag"] = (df["Coupon_Used"] == "Yes").astype(int)
df["net_merch"] = (df["Unit_Price"] * df["Quantity"] - df["Discount_Amount"]).round(2)

out = PROJ / "data" / "orders_clean.parquet"
df.to_parquet(out, index=False)
with open(PROJ / "data" / "clean_report.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)

print("清洗后:", df.shape, "->", out)
print(json.dumps(rep, ensure_ascii=False, indent=2))