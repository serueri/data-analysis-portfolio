# 原始数据放置说明

由于原始 CSV 体积与 Kaggle 数据许可原因，仓库不直接提交数据文件。复现前请把数据放到本目录：

```text
projects/01-order-analysis/data/ecommerce_orders_dataset.csv
```

## 下载方式

1. 打开 Kaggle 数据集页面：搜索 **E-Commerce Orders Dataset 2026**（或使用你下载时的原始页面）；
2. 下载 `ecommerce_orders_dataset.csv`；
3. 放到本目录，确认文件名为 `ecommerce_orders_dataset.csv`；
4. 回到上一级目录运行：

```powershell
python 01_prepare_data.py
python 02_analysis.py
```

数据规模应为 **30,000 行 × 41 列**；脚本会校验 4 条业务恒等式并生成 `orders_clean.parquet`、`clean_report.json`。

> 说明：该数据集为 Kaggle 社区公开的模拟交易数据，不是企业真实流水。
