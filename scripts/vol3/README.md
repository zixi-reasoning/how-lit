# scripts/vol3

第三部《宏观》的数据、状态机与图。这里的每一个历史数字都能从公开数据重新跑出来；书里的表和图不是手填的。

## 依赖

Python 3.10 以上，另需：

```sh
python3 -m pip install openpyxl pandas numpy matplotlib
```

`fetch_data.py` 只用标准库 `urllib`，不需要额外的下载工具。

## 运行顺序

在仓库根目录执行：

```sh
python3 scripts/vol3/fetch_data.py
python3 scripts/vol3/build_datasets.py
python3 scripts/vol3/model.py
python3 scripts/vol3/make_figures.py
python3 scripts/vol3/count_words.py
```

每一步的作用：

1. `fetch_data.py`：下载 Bank of England 千年数据工作簿和 FRED 的 `GDPCA` 序列，存到 `scripts/vol3/raw/`。原始文件不入库。
2. `build_datasets.py`：从工作簿抽取 1920 至 1940 年英国年度序列，计算 GDP 平减指数、实际消费、实际政府消费、实际 M4、政府消费占 GDP 比重和以 1929 年为 100 的指数；同时整理 1929 至 1940 年美国实际 GDP。输出 `data/uk_1920_1940.csv`、`data/us_1929_1940.csv` 和 `out/summary.json`。
3. `model.py`：跑 IS–LM 状态机，输出 `out/state_table.md`、`out/path_table.md`、`out/rounds_table.md` 和 `out/model_summary.json`。
4. `make_figures.py`：重画 `docs/public/vol3-keynes-uk.png` 和 `docs/public/vol3-keynes-islm.png`；图中文字一律英文。
5. `count_words.py`：统计本章汉字数，写到 `out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。原始文件只放在本地，不提交。

| 文件 | 数据集 | 发布机构 | URL |
| :-- | :-- | :-- | :-- |
| `boe-millennium.xlsx` | A Millennium of Macroeconomic Data for the UK | Bank of England | https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx |
| `fred-gdpca.csv` | Real Gross Domestic Product, chained 2017 dollars | U.S. Bureau of Economic Analysis via FRED | https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPCA |

用到的 Bank of England 工作表：

| 工作表 | 列 | 用途 | 单位 |
| :-- | :-- | :-- | :-- |
| `A8. UK Real GDP(A)` | Market prices | 实际 GDP | 百万英镑，2013 年价格 |
| `A9. Nominal GDP (A)` | Market prices | 名义 GDP，用于平减指数 | 百万英镑，当年价格 |
| `A11. GDP(E) components - values` | Household consumption，Government consumption | 实际消费与实际政府消费 | 百万英镑，当年价格 |
| `A50. Employment & unemployment` | Unemployment rate | 失业率 | 劳动力百分比 |
| `A31. Interest rates & asset ps` | Bank Rate, annual average | 银行利率 | 百分比 |
| `A47. Wages and prices` | CPI, spliced index 2015 = 100 | 价格交叉核对 | 指数 |
| `Q3. Qrtly money aggs 1870-2014` | Break-adjusted M4 | 广义货币 | 百万英镑，季度存量 |

`A11` 的政府消费用复合列（`Government consumption` 的 spliced 列），消费用链式复合列。`Q3` 的 M4 先把四个季度平均成年度值；1920 至 1940 年没有缺季度。

## 口径与缺口

- 实际 GDP、实际消费、实际政府消费和实际 M4 都用同一个 GDP 平减指数：名义 GDP 除以实际 GDP，再乘 100。这样四个实际序列的口径一致，代价是它们不等于官方分别平减的序列。
- 政府消费占 GDP 比重用当年价格的政府消费除以当年价格 GDP；它不是全部政府支出，不含转移支付、债务利息和公共投资。
- 失业率是 Bank of England 的 preferred measure，覆盖英国；1920 年以前的覆盖口径与 1920 年以后不完全一致，本章从 1920 年开始。
- M4 是广义货币存量，不是 M0 或 M2；它是季度存量，年度值是四个季度的简单平均。
- 英国 GDP 是 compromise/balanced estimates（GDP(A)），美国 GDP 是 BEA 的 GDPCA；两国的历史国民账户口径不同，图一只做方向比较，不做水平比较。
- 缺失值不插值、不补造。本章用到的 1920 至 1940 年英国序列没有缺年；美国序列从 1929 年开始，因为 `GDPCA` 从这一年开始。
- 消费函数和奥肯系数的回归样本是 1921 至 1939 年。1920 年是水平年的起点，差分只能从 1921 年开始；它同时是战后复员和价格调整的异常年。1940 年是战时动员年，排除在基准估计之外；正文报告了把 1940 年放回去的敏感性结果。
- 回归是描述性校准，不是结构估计。消费与收入同时决定，系数有联立偏误；19 个年度观测也不足以识别一个完整的 IS–LM 系统。

## 输出

- 清洗后的小表：`scripts/vol3/data/uk_1920_1940.csv`、`scripts/vol3/data/us_1929_1940.csv`。
- 脚本生成的表与摘要：`scripts/vol3/out/*.md`、`scripts/vol3/out/*.json`。
- 图：`docs/public/vol3-keynes-uk.png`、`docs/public/vol3-keynes-islm.png`。

## 主要结果

- 1921 至 1939 年，边际消费倾向的估计值是 0.480，标准误 0.077，R² 为 0.696，样本 19 年；对应的封闭经济乘数是 1.92。
- 同一窗口的奥肯系数是 −0.629，标准误 0.071，R² 为 0.823：实际 GDP 增长率每低一个百分点，失业率约上升 0.63 个百分点。
- 1929 至 1932 年，英国实际 GDP 下降 5.3%，失业率上升 8.2 个百分点，实际 M4 上升 13.2%，银行利率下降 2.5 个百分点。
- 1932 至 1937 年，英国实际 GDP 上升 22.9%，失业率下降 7.7 个百分点，实际政府消费上升 39.6%，实际 M4 上升 23.8%。
- 把 1.92 的乘数用于 1932 至 1937 年的实际政府消费增量，可以解释约 37.6% 的实际 GDP 恢复；其余部分不能用这一条渠道解释。
