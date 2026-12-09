# scripts/vol5

第五部《打字球》的数据、玩具状态机、估计结果与图。正文里的每一个数据数字都可以从公开数据重跑；原始文件不入库，清洗后的面板、估计结果和图由脚本生成。

## 依赖

Python 3.10 以上，另需：

```sh
python3 -m pip install pandas numpy matplotlib statsmodels lxml
```

`pandas.read_html` 用来解析 DOL 的网页表格，需要 `lxml`。脚本不依赖 `linearmodels`；双向固定效应用 `statsmodels` 的虚拟变量回归实现。

## 运行顺序

在仓库根目录执行：

```sh
python3 scripts/vol5/fetch_data.py
python3 scripts/vol5/build_dataset.py
python3 scripts/vol5/state_machine.py
python3 scripts/vol5/lit_toy.py
python3 scripts/vol5/estimate.py
python3 scripts/vol5/make_figures.py
python3 scripts/vol5/count_words.py
```

每一步的作用：

1. `fetch_data.py`：下载 BLS QCEW 的九个年度文件（2017 至 2025）和 DOL 的州最低工资历史表。BLS 的边缘缓存会对过快请求返回 `Access Denied`，脚本在每次请求之间等待六秒，并检查文件头。原始文件在 `raw/`，已在本目录的 `.gitignore` 里。
2. `build_dataset.py`：解析 QCEW 和 DOL 表，生成州年面板、2019 至 2024 年的横截面、四分位表和 2025 年检查表。
3. `state_machine.py`：生成三变量玩具 SCM 的状态表、识别策略对照表和 `toy_scm.json`。
4. `lit_toy.py`：把玩具表接到 `lit_operator.interact` 的 `Ball` 上，跑事实路径和反事实路径，输出 `out/lit_toy_trace.md`。
5. `estimate.py`：跑长差分、双向固定效应、连续处理事件研究和二分位事件研究，输出估计表。
6. `make_figures.py`：画因果图、事件研究图和散点图，写到 `docs/public/vol5-*.png`；图中文字一律英文。
7. `count_words.py`：统计本章汉字数，并检查“我们”、Unicode 箭头、施工标记和正文半角标点，写到 `out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。原始文件只放在本地，不提交。

| 文件 | 数据集 | 发布者 | URL |
| :-- | :-- | :-- | :-- |
| `qcew_722_YYYY.csv` | Quarterly Census of Employment and Wages，年度平均，私营，NAICS 722 | U.S. Bureau of Labor Statistics | `https://data.bls.gov/cew/data/api/YYYY/a/industry/722.csv` |
| `dol_minwage_history.html` | Changes in Basic Minimum Wages in Non-Farm Employment Under State Law: Selected Years 1968 to 2024 | U.S. Department of Labor, Wage and Hour Division | `https://www.dol.gov/agencies/whd/state/minimum-wage/history` |

QCEW 的 CSV 是“一年一行业”的全量文件；把 URL 里的 `YYYY` 换成 2017 至 2025，就得到各年的文件。DOL 的网页表格包含 1968 至 2024 年的州最低工资，脚本取 2014 至 2019 年和 2020 至 2024 年两张表，拼成 2017 至 2024 年的面板。

## 列、单位与清洗

QCEW 一行是一个地区、一个所有制、一个行业层级、一个年份的汇总。正文用到的列：

| 列 | 含义 | 单位或取值 |
| :-- | :-- | :-- |
| `area_fips` | 地区 FIPS | 州级为五位，州总计以 `000` 结尾 |
| `own_code` | 所有制 | 5 为私营 |
| `agglvl_code` | 汇总层级 | 55 为州级、六位 NAICS |
| `industry_code` | 行业 | 722 为餐饮服务与饮酒场所 |
| `annual_avg_emplvl` | 年度平均就业 | 人 |
| `annual_avg_estabs` | 年度平均机构数 | 家 |
| `avg_annual_pay` | 年平均工资 | 美元 |
| `disclosure_code` | 披露标记 | `N` 表示不披露 |

DOL 表的列是州名和年份，单位是美元每小时。清洗规则：

- 只保留私营（`own_code` 等于 5）、州级（`agglvl_code` 等于 55）、NAICS 722、州总计（`area_fips` 以 `000` 结尾）的行。
- 只保留 50 个州和哥伦比亚特区；去掉波多黎各、维尔京群岛、关岛。
- 最低工资取当年 1 月 1 日的州基本最低工资。单元格里出现区间或双轨时，取最大值；出现 `...` 时，按联邦 7.25 美元处理。
- 州法低于联邦时，实际执行联邦下限，所以有效最低工资取 `max(州值, 7.25)`。
- 地方最低工资（纽约市、波特兰、西雅图、湾区等）不进入州级变量；这会让这些地方的处理强度被低估。
- 没有插值，没有补造，没有模拟。

## 样本与缺失值

主面板是 51 个州乘 8 年，共 408 行；主估计用 2019 至 2024 年，共 306 个州年观测。事件研究用 2017 至 2024 年，共 408 个观测。

2017 至 2024 年，51 个州的就业和最低工资都没有缺失。2025 年的 QCEW 有 51 行，但阿拉斯加、特拉华、罗得岛、佛蒙特四个州的私营 NAICS 722 就业被标记为不披露，原始值为零；脚本在 `qcew_2025_check.csv` 里保留这些行，并把就业写成缺失。DOL 的年度表只到 2024 年，所以 2025 年不进主估计；它只用于检查数据是否还能下载、口径是否变化。

## 输出

- 面板：`data/state_minwage_restaurant_2017_2024.csv`。
- 横截面：`data/state_changes_2019_2024.csv`。
- 四分位表：`data/quartiles_2019_2024.csv`。
- 2025 年检查：`data/qcew_2025_check.csv`。
- 玩具 SCM：`out/state_table.md`、`out/identification_table.md`、`out/toy_scm.json`。
- LIT 轨迹：`out/lit_toy_trace.md`。
- 估计：`out/estimates.csv`、`out/event_study.csv`、`out/event_study_binary.csv`、`out/descriptives.csv`、`out/summary.md`。
- 图：`docs/public/vol5-dag.png`、`docs/public/vol5-event-study.png`、`docs/public/vol5-minwage-scatter.png`。
- 字数与检查：`out/word_counts.json`。

## 估计设定

长差分：

$$
\Delta \log E_s = \alpha + \beta \Delta \log w_s + \gamma \log E_{s,2019} + \varepsilon_s.
$$

按 2019 年就业加权，标准误用 HC1。双向固定效应：

$$
\log E_{it} = \alpha_i + \gamma_t + \beta \log w_{it} + \varepsilon_{it}.
$$

州和年固定效应，标准误按州聚类。事件研究用 2019 年作基准，处理强度是 2019 至 2024 年的最低工资对数变化，标准误按州聚类。

## 口径与缺口

- QCEW 的就业是雇主报告的在册就业，不是工时；它不能区分裁员和减工时。
- NAICS 722 包含餐馆、酒吧、餐饮服务；最低工资的效应在行业内部可能不同，州级汇总会把它们平均掉。
- 2020 年的疫情是最大的混杂。事件研究显示，负系数集中在 2020 年；加疫情控制以后，长差分的系数基本归零。
- 处理是交错的，双向固定效应在交错处理下会有负权重；正文说明了这一点，但没有跑 Callaway 与 Sant’Anna 或 Sun 与 Abraham 的估计量。
- 51 个州、6 个主年份，聚类标准误的渐近性质有限；p 值只能当作近似。
- 州级最低工资忽略地方最低工资；纽约市、波特兰、西雅图、湾区等地的处理强度被低估。
- QCEW 的年度平均值会被修订；正文的数字对应 2026-12-09 下载的版本。
