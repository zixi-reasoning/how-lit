# 第一卷交付说明

日期：2026-12-09。

## 字数

用 `python3 scripts/vol1/count_words.py` 统计，正则 `[\u4e00-\u9fff]`，只数汉字，不含标点、数字、英文和代码。

| 页面 | 汉字数 |
| :-- | --: |
| 卷首导言 | 4999 |
| 斯密：制针厂 | 9040 |
| 李嘉图：比较优势 | 8000 |
| 马克思：再生产 | 8038 |
| 计算争论：市场与计划 | 8030 |

四章都不少于 8000 字；导言在 3000 至 5000 字之间。

## 数据来源

访问日期统一为 2026-12-09。原始文件不入库，放在 `scripts/vol1/raw/`，由 `scripts/vol1/.gitignore` 忽略；清洗后的表在 `scripts/vol1/data/`。

| 章 | 数据集 | 发布机构 | URL | 用到的列或表 | 年份 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 斯密 | National Income, Prices, Wages, Land Rents, Population, England, 1209-1869 | Gregory Clark, UC Davis | https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/England%20NNI%20-%20Clark%20-%202015.xlsx | `Male Farm Wage`、`Work Days per Year`、`Land rents`、`Net National Income`、`Pop England` | 1700-1800 |
| 斯密 | Prices of 22 domestic farm products, 1500-1914 | Gregory Clark, UC Davis | https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/farm2002.xls | `Wheat (s./bu.)` | 1700-1800 |
| 李嘉图 | 同上两个 Clark 工作簿 | Gregory Clark, UC Davis | 同上 | 同上，另加 `Price Index - Cost of Living` | 1770-1820 |
| 马克思 | A Millennium of Macroeconomic Data for the UK | Bank of England | https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx | A48、A50、A54、A8 | 1855-1900 |
| 计算争论 | UK Input-Output Analytical Tables, 2019 | Office for National Statistics | https://www.ons.gov.uk/file?uri=%2Feconomy%2Fnationalaccounts%2Fsupplyandusetables%2Fdatasets%2Fukinputoutputanalyticaltablesdetailed%2F2019%2Fnasu1719pr.xlsx | 产品对产品国内使用表（基本价格），105 个产品 | 2019 |

口径与缺失值写在每章“自己动手”的正文里，也在 `scripts/vol1/README.md` 里。没有插值，没有补造；某个序列缺年就不进入那一年的计算。

## 图

全部由 `scripts/vol1/make_figures.py` 生成，图中文字为英文，文件在 `docs/public/`。

- `vol1-smith-output.png`：制针厂产出地形。
- `vol1-smith-transition.png`：55 个状态的转移矩阵。
- `vol1-smith-data.png`：1700 至 1800 年小麦价格、农业工资与人口。
- `vol1-ricardo-ppf.png`：两国与世界的生产可能性边界。
- `vol1-ricardo-data.png`：1770 至 1820 年小麦价格、地租份额与农业工资。
- `vol1-marx-reproduction.png`：两部门平衡积累路径。
- `vol1-marx-data.png`：1855 至 1900 年实际工资、工时与生产率。
- `vol1-calculation-info.png`：中央与地方的信息分布。
- `vol1-calculation-convergence.png`：计划与市场在 ONS 表上的收敛。

## 脚本

运行顺序：

```sh
python3 scripts/vol1/fetch_data.py
python3 scripts/vol1/build_datasets.py
python3 scripts/vol1/io_model.py
python3 scripts/vol1/state_machines.py
python3 scripts/vol1/make_figures.py
python3 scripts/vol1/count_words.py
```

依赖：`pandas`、`numpy`、`matplotlib`、`openpyxl`、`xlrd`。详见 `scripts/vol1/README.md`。

状态转移表由 `scripts/vol1/state_machines.py` 生成；投入产出迭代由 `scripts/vol1/io_model.py` 生成。章节里的表是脚本输出的副本，重跑脚本会得到同样的数字。

## 构建

`npm run docs:build` 通过，Vitepress 2.0.0-alpha.15。构建输出里：

- 四章的 MathJax 容器数量分别为 86、134、142、180，公式正常渲染。
- 九张图都以 `/how-lit/vol1-*.png` 的路径出现。
- 第一卷页面里没有未完成标记或施工标记。
- 侧边栏包含“计算争论：市场与计划”。

## 风格检查

- 章节正文没有第一人称复数代词。
- 书稿源文件没有 Unicode 箭头（`grep` 为 0）；动作写成 `c -> a` 这样的行内代码，靠 Fira Code 连字显示为箭头。构建产物里的 MathJax 公式箭头是 `\to` 的渲染结果，不属于正文符号。
- 正文标点为全角，引号为弯引号；半角标点只出现在数学、代码、Markdown 表格分隔符和链接里。
- 每章末尾有“课后思考”，5 道开放题，不给答案。
- 每章“自己动手”末尾指向 `scripts/vol1/`，读者可以自己跑。
