# 数据字典 · 电商订单表（E-Commerce Orders 2026）

> 原始 41 列 + 派生 8 列 = `data/orders_clean.parquet` 的 49 列；30,000 行，无缺失、无重复订单号。

## 一、订单与客户标识（5 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Order_ID | 订单号（主键） | ORD 开头，30,000 个，唯一 |
| Customer_ID | 客户号 | CUST 开头，8,683 个；人均 3.46 单（1–14 单） |
| Order_Date | 下单日期 | 2023-01-01 ~ 2026-12-31，1,461 天 |
| Year / Month / Day | 年 / 月 / 日 | 2023–2026；1–12；1–31 |
| Day_Of_Week / Quarter | 星期 / 季度 | Monday–Sunday；Q1–Q4 |

## 二、客户属性（6 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Customer_Age | 客户年龄 | 18–75，均值 36.4 |
| Customer_Gender | 性别 | Female 14,863 / Male 14,552 / Other 585 |
| Country | 国家 | 10 国，每国约 3,000 单 |
| City | 城市 | 10 个国际城市，**与国家无对应关系**（Germany 订单最大城市占比仅 10.5%）→ 分析只用 Country |
| Customer_Segment | 客户分层 | Returning 11,987 / New 7,794 / Loyal 7,214 / Premium 3,005 |
| Membership_Status | 会员等级 | Standard 16,049 / Silver 7,246 / Gold 4,916 / Platinum 1,789 |

## 三、商品与价格（8 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Product_ID | 商品号 | 2,500 个 |
| Product_Category | 一级品类 | 8 个：Electronics / Home & Kitchen / Fashion / Sports / Beauty / Groceries / Toys / Books |
| Product_Subcategory | 二级品类 | 32 个（如 Bags、Women Clothing、Fiction…） |
| Brand | 品牌 | 10 个，订单量基本均匀（各 ~3,000） |
| Unit_Price | 单价 | 3.84–1,940.0，中位数 60.7 |
| Quantity | 件数 | 1–11，均值 3.08 |
| Discount_Percent | 折扣百分比 | 0–40（0/5/10/…/40 共 9 档），均值 12.6 |
| Discount_Amount | 折扣金额 | = Unit_Price × Quantity × Discount_Percent / 100（最大误差 0.005，四舍五入） |

## 四、金额与利润（5 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Shipping_Cost | 运费 | 均值 10.3 |
| Tax_Amount | 税费 | 均值 29.1 |
| Order_Amount | 订单最终金额 = 单价×件数 − 折扣 + 运费 + 税费 | 6.67–10,314.27，均值 379.0，中位 171；恒等式最大误差 0.00 |
| Profit_Margin_Percent | 毛利率(%) | 3–56.6，均值 21.97 |
| Profit_Amount | 利润额 = Order_Amount × Profit_Margin_Percent / 100 | 均值 73.9；合计 $2,215,916（最大误差 0.005） |

## 五、支付 / 流量 / 履约（8 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Coupon_Used | 是否用券 | Yes 20,429 / No 9,571（用券订单平均折扣 17.8% vs 不用券 1.6%） |
| Payment_Method | 支付方式 | 6 类，各 ~5,000 单 |
| Device_Type | 下单设备 | Mobile 18,538 / Desktop 9,085 / Tablet 2,377 |
| Traffic_Source | 流量来源 | 6 类，各 ~5,000 单 |
| Shipping_Method | 配送方式 | Standard 16,420 / Express 7,914 / Pickup 2,955 / Same Day 2,711 |
| Warehouse_Region | 仓库区域 | 5 个，各 ~6,000 单（对时效无解释力，eta²=0.0004） |
| Delivery_Days | 配送时长（天） | 0–13，均值 4.44；≥9 天 1,205 单（4.0%） |
| Season / Holiday_Season | 季节 / 是否节假日季 | 4 季均衡；节假日季 Yes 4,450 单（14.8%） |

## 六、评价与标签（4 列）

| 字段 | 含义 | 取值 / 口径 |
|---|---|---|
| Order_Status | 订单状态 | Delivered 19,497 / Shipped 3,469 / Returned 3,033 / Processing 2,230 / Cancelled 1,771 |
| Returned | 是否退货 | Yes 3,033（10.11%）——与 `Order_Status=="Returned"` **完全等价**，二选一 |
| Review_Rating | 评分（1–5） | 均值 4.05，偏态；≥9 天订单掉到 3.53 |
| Customer_Lifetime_Value | 客户终身价值 | 20–50,000，均值 4,372（数据内为随机分布，无分析价值） |
| High_Value_Order | 高价值订单标签 | Yes 7,501（25.0%）≡ **Order_Amount ≥ 388.19（P75）**，规则准确率 100% → 阈值标签，不能当预测目标 |

## 七、派生字段（8 列，`01_prepare_data.py` 生成）

| 字段 | 含义 |
|---|---|
| dow_num | 星期数字（Monday=0 … Sunday=6），已校验与 Order_Date 一致 |
| is_returned | 退货 0/1（= Returned=="Yes"） |
| is_high_value | 高客单 0/1（= High_Value_Order=="Yes"） |
| order_month | 订单月份（YYYY-MM，36 个月） |
| discount_bucket | 折扣分桶：0% / 1-10% / 11-20% / 21-30% / 31-40% |
| delivery_bucket | 时效分桶：0-3天 / 4-6天 / 7-8天 / 9天+ |
| coupon_flag | 是否用券 0/1 |
| net_merch | 折后商品净额 = Unit_Price×Quantity − Discount_Amount |

## 八、数据质量校验结论（`data/clean_report.json`）

| 校验项 | 结果 |
|---|---|
| 缺失值 | 0 个（30,000 × 41） |
| 重复 Order_ID | 0 |
| 金额恒等式 | 最大绝对误差 0.00 ✔ |
| 利润恒等式 | 最大绝对误差 0.005（四舍五入）✔ |
| 折扣金额公式 | 最大绝对误差 0.005 ✔ |
| Returned ⇔ Order_Status=Returned | 100% 一致 ✔ |
| High_Value_Order ⇔ Order_Amount ≥ 388.19 | 100% 一致 ✔（阈值标签） |
| City ↔ Country | ✘ 无地理对应（每国 10 城均匀分布）→ 只用 Country |