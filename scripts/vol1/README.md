# scripts/vol1

第一卷《政治经济学》的数据、状态机与图。这里的每一个数字都可以从公开数据重新跑出来；书里的表和图不是手填的。

## 依赖

Python 3.10 以上，另需：

```sh
python3 -m pip install pandas numpy matplotlib openpyxl xlrd
```

`fetch_data.py` 只用标准库 `urllib`，不需要额外的下载工具。

## 运行顺序

在仓库根目录执行：

```sh
python3 scripts/vol1/fetch_data.py
python3 scripts/vol1/build_datasets.py
python3 scripts/vol1/io_model.py
python3 scripts/vol1/state_machines.py
python3 scripts/vol1/make_figures.py
python3 scripts/vol1/count_words.py
```

每一步的作用：

1. `fetch_data.py`：把四个原始文件下载到 `scripts/vol1/raw/`。原始文件不入库，`raw/` 已在本目录的 `.gitignore` 里。
2. `build_datasets.py`：从原始工作簿里抽取年度序列，生成 `data/smith_1700_1800.csv`、`data/ricardo_1770_1820.csv`、`data/marx_1855_1900.csv` 和它们的十年平均表；同时写出 `out/summary.json`。
3. `io_model.py`：解析 ONS 2019 年投入产出表，聚合为十个部门，生成 `data/io_*.csv` 和 `out/io_summary.json`；跑计划和市场两种不动点迭代。
4. `state_machines.py`：生成斯密、李嘉图、马克思和计算争论四章的状态转移表，写到 `out/*.md` 和 `out/*.json`。
5. `make_figures.py`：把 `docs/public/vol1-*.png` 全部重画一遍；图中的文字一律英文。
6. `count_words.py`：统计第一卷各章的汉字数，写到 `out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。原始文件只放在本地，不提交。

| 文件 | 数据集 | 发布机构 | URL |
| :-- | :-- | :-- | :-- |
| `boe-millennium.xlsx` | A Millennium of Macroeconomic Data for the UK | Bank of England | https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx |
| `england-nni-2015.xlsx` | National Income, Prices, Wages, Land Rents, Population, England, 1209-1869 | Gregory Clark, UC Davis | https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/England%20NNI%20-%20Clark%20-%202015.xlsx |
| `farm2002.xls` | Prices of 22 domestic farm products, 1500-1914 | Gregory Clark, UC Davis | https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/farm2002.xls |
| `ons-ioat-2019.xlsx` | UK Input-Output Analytical Tables, 2019 | Office for National Statistics | https://www.ons.gov.uk/file?uri=%2Feconomy%2Fnationalaccounts%2Fsupplyandusetables%2Fdatasets%2Fukinputoutputanalyticaltablesdetailed%2F2019%2Fnasu1719pr.xlsx |

用到的序列：

- 斯密：Clark 年度表的农业日工资、年工作天数、英格兰人口；Clark 农场价格表的小麦价格（先令每蒲式耳）。
- 李嘉图：同上，再加 Clark 年度表的地租与净国民收入；地租份额等于地租除以净国民收入。
- 马克思：Bank of England 千年序列的 A48 实际消费工资指数（1900 年等于 100）、A50 总就业、A54 平均周工时与年工时、A8 实际 GDP（2013 年价格）。
- 计算争论：ONS 2019 年产品对产品国内使用表（基本价格），105 个产品；劳动系数用雇员报酬除以总产出。

## 输出

- 清洗后的小表：`scripts/vol1/data/*.csv`。
- 脚本生成的表与摘要：`scripts/vol1/out/*.md`、`scripts/vol1/out/*.json`。
- 图：`docs/public/vol1-*.png`。

## 口径与缺口

- 历史工资是日工资或周工资，不是小时工资；除非正文另作说明，所有“一天能买多少”都按日工资除以当日小麦价格计算，不把工作日长度偷偷加进去。
- 小麦价格是英格兰年度均价，单位为先令每蒲式耳；一英镑等于二十先令，一先令等于十二便士。
- 地租份额是 Clark 的“Land rents”除以“Net National Income”，是一个粗略的分配指标，不等于李嘉图理论里的边际地租份额。
- 马克思一节的实际工资指数覆盖大不列颠，GDP 与就业覆盖英国；两者口径不完全一致，正文把它当作方向性证据，不当作精确的增长率。
- ONS 投入产出表是 2019 年、基本价格、国内使用；进口、税收和最终消费的细分列在原始表里，脚本只用其中与正文一致的部分。
- 缺失值不插值、不补造；某个序列在某年没有数，就不进入那一年的计算。十年平均表里的 `n_years` 记录实际参与平均的年数。
