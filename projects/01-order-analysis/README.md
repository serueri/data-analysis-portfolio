# 01 · 电商订单经营分析（30,000 单 × 41 列）

> 经营分析 / 商业分析 / 数据分析 · Python 清洗 + 统计归因 + Plotly 离线看板

- **在线交互看板**：<https://serueri.github.io/data-analysis-portfolio/dashboards/order-dashboard.html>
- **Notebook**：[../../notebooks/01_order_analysis.ipynb](../../notebooks/01_order_analysis.ipynb)
- **主脚本**：`02_analysis.py`（`# %%` 分块，与 Notebook 一致）
- **指标存档**：`metrics.json`；**图表**：`figures/`；**数据字典**：`data_dictionary.md`

## 1. 数据来源与声明

- 数据集：Kaggle 社区公开数据集 **E-Commerce Orders Dataset 2026**（`ecommerce_orders_dataset.csv`）
- 规模：**30,000 笔订单 × 41 列**，2023-01-01 ~ 2026-12-31，8 大品类 / 32 个子类 / 2,500 个商品 / 10 国 / 8,683 位客户。
- **诚实声明**：该数据集为 Kaggle 社区公开的**模拟交易数据**（作者生成），**不是企业真实流水**。本项目用于演示「拿到一张 41 列订单宽表后，如何做质量校验 → 业务诊断 → 统计归因 → 看板建议」的完整链路；结论只在本数据集口径内成立。

## 2. 核心结论

| 维度 | 结果 |
|---|---|
| 大盘 | 4 年 GMV **$1,137 万**，利润 **$222 万**，综合毛利率 **19.5%**，客单价 **$379**，退货率 **10.1%** |
| 趋势 | 4 年 GMV 累计 **−4.9%**（同比 −5.6% / −0.2% / +0.9%），月度 CV **8.2%**，无显著旺季 |
| 品类 | Electronics 用 15.7% 订单贡献 **55.6% GMV**，但毛利率 **16.5%** 为最低；利润占比 47.0% |
| 折扣 | 折扣 0% → 31–40% 档：毛利率 **25.0% → 16.2%**、高客单占比 28.4% → 20.2%、客单价 **$428 → $300**；退货率无显著变化（p = 0.29） |
| 折扣净效应 | 控制品类 / 会员 / 用券 / 件数后，折扣每 +10pp → 毛利率 **−2.39pp**（t = −42.0，R² = 0.249）；用券本身不显著（p = 0.88） |
| 履约时效 | 配送 ≥9 天订单 1,205 单（4.0%）：评分 **3.53 vs 4.07**（t = −24.6），退货率 **14.8% vs 9.9%**（+49%，p = 5.6e-8） |
| 时效因子 | `Shipping_Method` 的 eta² = **0.271**（唯一主因子），Country = 0.037，其余 < 0.05% |
| 客户与退货 | 退货率：Fashion 13.9%、Bags 15.6%、Women Clothing 14.6%；Top10% 客户贡献 32.1% GMV，Top20% 贡献 51.3% |

### 技术校验：发现标签泄漏后主动停掉建模

- `High_Value_Order` 可被精确反推为 `Order_Amount ≥ 388.19`（P75），规则准确率 **100%**；
- 含金额特征的模型验证 AUC = 1.0，属于**标签泄漏**，不能当作预测能力 → 主动放弃“高价值订单预测”，改做规则与归因；
- 退货预测 AUC **0.525**、评分回归 R² **0.022** → 同样如实记录为无信号，不硬做模型。

## 3. 目录说明

```text
01-order-analysis/
├── 01_prepare_data.py      # 类型修正、4 条业务恒等式校验、派生字段
├── 02_analysis.py          # 业务版 + 技术版全部分析，输出 figures/ + metrics.json + dashboard.html
├── _common.py              # 字体、指标存档、Plotly 看板拼装
├── data_dictionary.md      # 字段口径与数据质量说明
├── metrics.json            # 机器可读指标
├── figures/                # 5 张分析图（大盘 / 品类 / 折扣 / 时效 / 退货与集中度）
└── data/README.md          # 原始数据下载与放置说明（数据不随仓库提交）
```

## 4. 复现步骤

```powershell
# 在仓库根目录安装依赖后
cd projects/01-order-analysis
# 按 data/README.md 下载 ecommerce_orders_dataset.csv 放入 data/
python 01_prepare_data.py
python 02_analysis.py
```

输出：`figures/*.png`、`metrics.json`、`dashboard.html`（与仓库内 `dashboards/order-dashboard.html` 一致）。

## 5. 口径与局限

1. 模拟数据只用于演示方法，不能外推到真实企业；
2. 4 条业务恒等式（金额、利润、折扣额、Returned ⇔ Order_Status）全部通过，但 `City` 与国家无地理对应，未用于地域分析；
3. OLS 给出的是控制变量后的相关性净效应，不是因果实验；折扣策略上线前仍应做 A/B 测试；
4. `High_Value_Order` 是阈值标签，任何包含 `Order_Amount` 的“高价值预测”都会泄漏，面试可主动讲这个坑。
