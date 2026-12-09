# scripts/vol2

第二部《微观》的数据、两个小模型与图。这里的数字都可以从公开数据重新跑出来；书里的表和图不是手填的。

## 依赖

Python 3.10 以上，另需：

```sh
python3 -m pip install pandas numpy matplotlib openpyxl xlrd
```

`fetch_data.py` 只用标准库 `urllib`。

## 运行顺序

在仓库根目录执行：

```sh
python3 scripts/vol2/fetch_data.py
python3 scripts/vol2/build_datasets.py
python3 scripts/vol2/walras_model.py
python3 scripts/vol2/make_figures.py
python3 scripts/vol2/count_words.py
```

每一步的作用：

1. `fetch_data.py`：把两个原始工作簿下载到 `scripts/vol2/raw/`。原始文件不入库，`raw/` 已在本目录的 `.gitignore` 里。
2. `build_datasets.py`：从工作簿抽取 1700 至 1913 年的年度序列，生成 `data/wheat_1700_1913.csv`、`data/wheat_20year.csv` 和 `out/summary.json`。
3. `walras_model.py`：解三商品交换经济的均衡，跑 tâtonnement，生成 `out/tatonnement_table.md`、`out/lambda_table.md`、`out/edgeworth_table.md` 和 `out/model_summary.json`。
4. `make_figures.py`：画 `docs/public/vol2-walras-tatonnement.png`、`vol2-walras-edgeworth.png`、`vol2-walras-data.png`；图中的文字一律英文。
5. `count_words.py`：统计第二章的汉字数，并检查箭头、半角标点和禁用词；结果写到 `out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。原始文件只放在本地，不提交。

| 文件 | 数据集 | 发布机构 | URL |
| :-- | :-- | :-- | :-- |
| `boe-millennium.xlsx` | A Millennium of Macroeconomic Data for the UK | Bank of England | https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx |
| `farm2002.xls` | Prices of 22 domestic farm products, 1500-1914 | Gregory Clark, UC Davis | https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/farm2002.xls |

用到的列：

- `A47. Wages and prices` 表的 `Composite Average Weekly Earnings series`：名义周工资，单位英镑；1700 至 1913 年逐年。
- 同一表的 `Consumer Price Index (CPI) - preferred measure`：消费者价格指数，2015 年等于 100；工作簿把指数存成小数，脚本乘以 100 还原成 77.47 这样的读数。
- `Sheet1` 表的 `Wheat (s./bu.)`：小麦价格，单位先令每蒲式耳；1700 至 1913 年逐年。

## 口径

- 实际小麦价格等于名义小麦价格（先令除以 20 换成英镑）除以物价指数（2015 年等于 100，除以 100 换成平减因子）。正文只给 1700 年等于 100 的指数，不给绝对英镑数，避免把 2015 年物价与 2015 年小麦价格混为一谈。
- 小麦工资等于周工资（英镑）除以小麦价格（英镑每蒲式耳），单位是蒲式耳每周。它衡量一个全职工人一周的工资能买多少小麦，不是全部消费。
- 二十年表里的水平值是窗口内年度值的算术平均；`price_vol_pct` 与 `wage_vol_pct` 是窗口内年度对数变化的标准差，单位是百分比。窗口的第一年使用上一年的价格计算变化；第一个窗口因此少一个变化，其余窗口的变化数等于窗口年数。
- 1700 至 1913 年的合并面板没有缺失值；脚本遇到缺失会直接报错，不插值、不补造。原始序列在这个窗口之外有缺失或断点，脚本按年份裁掉，不进入计算。
- 小麦价格是英格兰年度均价；周工资是英格兰与英国的复合序列；两者口径不完全一致，正文把它当作方向性证据，不当作精确的因果估计。

## 输出

- 清洗后的年度表与二十年表：`scripts/vol2/data/*.csv`。
- 模型表与摘要：`scripts/vol2/out/*.md`、`out/*.json`。
- 图：`docs/public/vol2-*.png`。
- 字数与检查：`scripts/vol2/out/word_counts.json`。
