# 原始数据放置说明

由于原始 Excel 文件约 45.6 MB，超过 GitHub 建议的普通文件提交大小，仓库不直接提交数据文件。复现前请把数据放到本目录：

```text
projects/02-customer-retention-analysis/data/online_retail_II.xlsx
```

## 下载方式

1. 打开 UCI Machine Learning Repository：
   <https://archive.ics.uci.edu/dataset/502/online+retail+ii>
2. 下载 **Online Retail II** 的 Excel 文件（通常名为 `Online Retail II.xlsx` 或 `online_retail_II.xlsx`）；
3. 重命名为 `online_retail_II.xlsx`，放到本目录；
4. 回到上一级目录运行：

```powershell
python 01_prepare_data.py
python 02_analysis.py
```

脚本会读取两个 sheet（`Year 2009-2010`、`Year 2010-2011`），共 **1,067,371 行 × 8 列**；首次运行会转存 `online_retail_ii_raw.parquet`，之后直接读 parquet。

> 数据集引用：Chen, D. (2012/2019). Online Retail II. UCI Machine Learning Repository. 页面标注 CC BY 4.0。  
> 这是英国线上礼品零售商 2009-12-01 ~ 2011-12-09 的真实交易流水，不是模拟数据。
