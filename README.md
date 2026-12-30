# 孟嘉鹏 · 数据分析作品集

> 2027 届本科 · 大数据管理与应用 · 求职方向：数据分析 / 商业分析 / 用户运营分析

**在线作品集（部署 GitHub Pages 后）**：<https://serueri.github.io/data-analysis-portfolio/>

本仓库包含 2 个端到端电商分析项目，全部交付 **可运行 Python 脚本、已执行 Jupyter Notebook、Plotly 交互看板（在线走 CDN 精简库并带本地回退）和项目说明**。页面中出现的每个数字都能回到 `metrics.json` 与 Notebook 输出。

## 项目入口

| 项目 | 一句话 | 交互看板 | Notebook |
|---|---|---|---|
| **01 电商订单经营分析** | 30,000 单 × 41 列经营诊断：折扣、毛利、履约时效与退货 | [打开看板](https://serueri.github.io/data-analysis-portfolio/dashboards/order-dashboard.html) | [01_order_analysis.ipynb](notebooks/01_order_analysis.ipynb) |
| **02 电商客户复购与留存分析** | UCI Online Retail II 106.7 万行真实交易：RFM、Cohort、复购预测与高潜名单 | [打开看板](https://serueri.github.io/data-analysis-portfolio/dashboards/retention-dashboard.html) | [02_customer_retention_analysis.ipynb](notebooks/02_customer_retention_analysis.ipynb) |

## 核心结果速览

### 01 电商订单经营分析（Kaggle 公开模拟交易数据 · 30,000 单 × 41 列）

- **大盘**：4 年 GMV **$1,137 万**、利润 **$222 万**、综合毛利率 **19.5%**、客单价 **$379**、退货率 **10.1%**；4 年 GMV 累计 **−4.9%**，月度 CV **8.2%**，无显著旺季。
- **品类结构**：Electronics 以 15.7% 订单贡献 **55.6% GMV**，但毛利率 **16.5%** 为最低。
- **折扣代价**：折扣从 0% 到 31–40% 档，毛利率 **25.0% → 16.2%**、客单价 **$428 → $300**；控制品类/会员/用券/件数后，OLS 显示折扣每 +10pp → 毛利率 **−2.39pp**（t = −42.0，R² = 0.249）。
- **履约时效**：配送 ≥9 天订单（4.0%）评分 **3.53 vs 4.07**、退货率 **14.8% vs 9.9%**；`Shipping_Method` 的 eta² = **0.271**。
- **技术校验**：反推 `High_Value_Order ≡ Order_Amount ≥ 388.19`（规则准确率 100%），含金额特征模型 AUC = 1.0 属于**标签泄漏** → 主动放弃建模；退货 AUC 0.525、评分 R² 0.022，如实记为无信号。

### 02 电商客户复购与留存分析（UCI Online Retail II 真实交易 · 1,067,371 行 × 8 列）

- **清洗**：1,067,371 → **790,702 行（74.1%）** / 5,852 客户 / 36,594 单 / **£1,737.7 万**；剔除缺 Customer ID 22.8%、C 取消单 1.83%、非商品科目收入 4.12%。
- **客户结构**：复购客户 72.4% → **96.8% 收入**；Top10% 客户贡献 **63.9%**；RFM「重要价值 + 重要保持」32.9% 客户 → **82.9% 收入**。
- **留存**：Cohort 次月留存 **20.4%**、第 12 月 **16.7%**；年度留存 63.2%；R ≤ 30 天未来 90 天复购率 **65.6%**，R > 365 天仅 **6.2%**；R > 90 天客户占 **50.7%**。
- **建模**：快照 5,016 客户（正样本 34.1%）× 29 维，80/20 分层 + 5 折 CV；LightGBM 测试集 **AUC 0.847 / PR-AUC 0.773 / Lift@10% 2.73**，OOF AUC 0.827（LR 0.841）。
- **名单效率**：5 折 OOF Top10% 名单 **501 人**，命中 **453 人**，精准率 **90.4%**、Lift **2.65**，覆盖 **62.6% 未来 90 天 GMV**。

> **诚实声明**：项目一是 Kaggle 社区公开的**模拟交易数据**，不是企业真实流水；项目二是 UCI 真实交易数据，只有 2 年、单一英国礼品零售商，结论外推需谨慎。Lift 是预测排序效率，不是发券的增量 ROI，增量需 A/B 实验验证。

## 仓库结构

```text
data-analysis-portfolio/
├── index.html                     # GitHub Pages 作品集首页（自包含 CSS/JS）
├── dashboards/                    # 两个可交互 Plotly 看板（CDN 优先 + 本地精简库回退，离线可用）
│   ├── order-dashboard.html       # 使用 plotly-basic.min.js（订单项目仅需基础图表）
│   ├── retention-dashboard.html   # 使用 plotly-cartesian.min.js（含 heatmap）
│   ├── plotly-basic.min.js        # 本地回退库
│   └── plotly-cartesian.min.js    # 本地回退库
├── notebooks/                     # 已执行的 Jupyter Notebook（含图表输出）
│   ├── 01_order_analysis.ipynb
│   └── 02_customer_retention_analysis.ipynb
├── projects/
│   ├── 01-order-analysis/         # 清洗/分析脚本、metrics、figures、数据字典
│   └── 02-customer-retention-analysis/
├── requirements.txt
├── deploy_to_github.ps1           # 一键替换占位符并推送 GitHub
├── DEPLOY.md                      # GitHub Pages 部署步骤与排错
└── README.md
```

## 本地复现

环境：Python 3.10+（建议 3.10–3.12）。

```powershell
git clone https://github.com/serueri/data-analysis-portfolio.git
cd data-analysis-portfolio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

两个项目的原始数据不随仓库提交（体积 / 许可原因），按各自 `data/README.md` 下载放置后运行：

```powershell
# 项目 01：把 ecommerce_orders_dataset.csv 放到 projects/01-order-analysis/data/
cd projects/01-order-analysis
python 01_prepare_data.py
python 02_analysis.py

# 项目 02：把 online_retail_II.xlsx 放到 projects/02-customer-retention-analysis/data/
cd ../02-customer-retention-analysis
python 01_prepare_data.py
python 02_analysis.py
```

脚本与 Notebook 均已改为相对路径，无需修改本机路径。也可直接在 GitHub 上阅读 `.ipynb` 与源码。

## 本地预览作品集页面

```powershell
# 在仓库根目录执行；不要直接双击 index.html 后点击看板（浏览器对本地相对路径限制较少，但建议用本地服务器）
python -m http.server 8000
```

打开 <http://localhost:8000/>，点击两个项目按钮即可查看交互看板。

## 部署到 GitHub Pages

完整步骤、常见报错和更新方法见 [DEPLOY.md](DEPLOY.md)。最短路径：

1. 在 GitHub 新建 public 仓库 `data-analysis-portfolio`（不要勾选 README / .gitignore）。
2. 在本地仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy_to_github.ps1 -GitHubUser <你的GitHub用户名>
```

3. 打开仓库 **Settings → Pages**，Source 选择 **Deploy from a branch**，Branch 选择 **main / (root)** 并保存。
4. 1–2 分钟后访问 `https://<你的GitHub用户名>.github.io/data-analysis-portfolio/`。

## 联系

- 邮箱：<2991698102@qq.com>
- 求职城市：上海 / 广州 / 深圳
- 项目 Notebook 与离线看板可面试现场演示
