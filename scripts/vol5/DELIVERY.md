# vol5 交付说明

## 字数

正文汉字数：15,871。统计口径是正则 `[\u4e00-\u9fff]`，包含标题、表格内的汉字，不包含代码、URL 和 LaTeX。分节字数见 `scripts/vol5/out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。全部数据真实下载、清洗、跑通；没有模拟，没有插值。

| 数据 | 发布机构 | URL | 用途 |
| :-- | :-- | :-- | :-- |
| QCEW 年度平均，私营，NAICS 722，2017 至 2025 | U.S. Bureau of Labor Statistics | `https://data.bls.gov/cew/data/api/YYYY/a/industry/722.csv` | 州级餐馆就业、机构数、年平均工资 |
| 州最低工资历史表，1968 至 2024 | U.S. Department of Labor, Wage and Hour Division | `https://www.dol.gov/agencies/whd/state/minimum-wage/history` | 州最低工资，2017 至 2024 |

主估计样本：51 个州和哥伦比亚特区，2019 至 2024 年，306 个州年观测。事件研究：2017 至 2024 年，408 个观测。2025 年 QCEW 已下载，但阿拉斯加、特拉华、罗得岛、佛蒙特四个州的私营 NAICS 722 就业不披露；DOL 的年度表也只到 2024 年，所以 2025 年不进主估计。

## 图

三张图，图内文字一律英文：

- `docs/public/vol5-dag.png`：观测图与干预后的截断图。
- `docs/public/vol5-event-study.png`：2017 至 2024 年事件研究系数与百分之九十五置信区间。
- `docs/public/vol5-minwage-scatter.png`：最低工资增长与餐馆就业增长的散点图。

## 脚本

- `scripts/vol5/fetch_data.py`：下载原始数据。
- `scripts/vol5/build_dataset.py`：清洗、合并、生成面板和横截面。
- `scripts/vol5/state_machine.py`：生成玩具 SCM 的状态表和识别策略表。
- `scripts/vol5/lit_toy.py`：把玩具表接到 `lit_operator.interact` 的 `Ball` 上，跑事实与反事实路径。
- `scripts/vol5/estimate.py`：长差分、双向固定效应、事件研究、二分位事件研究。
- `scripts/vol5/make_figures.py`：画三张图。
- `scripts/vol5/count_words.py`：统计汉字并检查禁用模式。
- `scripts/vol5/README.md`：依赖、运行顺序、列名、单位、缺失值处理、口径与缺口。

运行顺序：

```sh
python3 scripts/vol5/fetch_data.py
python3 scripts/vol5/build_dataset.py
python3 scripts/vol5/state_machine.py
python3 scripts/vol5/lit_toy.py
python3 scripts/vol5/estimate.py
python3 scripts/vol5/make_figures.py
python3 scripts/vol5/count_words.py
```

## 关键估计

| 设定 | 系数 | 标准误 | p 值 |
| :-- | :--: | :--: | :--: |
| 长差分，未加权 | 负 0.062 | 0.043 | 0.148 |
| 长差分，按 2019 年就业加权 | 负 0.097 | 0.054 | 0.070 |
| 长差分，加权，加规模控制 | 负 0.100 | 0.058 | 0.084 |
| 长差分，加权，加规模与 2020 年冲击 | 负 0.011 | 0.038 | 0.776 |
| 双向固定效应，2019 至 2024 | 正 0.069 | 0.041 | 0.095 |
| 事件研究，2024 | 负 0.062 | 0.046 | 0.180 |
| 最高与最低四分位，2024 | 负 0.043 | 0.022 | 0.053 |

## 被数据推翻或削弱的判断

1. “最低工资涨得多的州，餐馆就业会明显下降。”长差分加权估计是负 0.100，边缘显著；但事件研究显示负号集中在 2020 年，2022 年以后系数在负 0.05 到负 0.07 之间，置信区间跨过零；加 2020 年冲击控制后，系数变成负 0.011。负号可能是疫情，不是工资。

2. “双向固定效应和长差分会给同一个答案。”没有。长差分给负号，双向固定效应给正 0.069；事件研究的长期系数又回到负号。三个估计量比较的是不同的变异，符号不一致。

3. “2021 至 2024 的恢复期会延续 2019 至 2024 的负效应。”没有。恢复期回归给出正 0.111，p 值 0.014；高涨幅州在疫情后恢复得更快。这个正号很可能是均值回归，但它说明把 2020 年当成普通年份会把疫情当成政策。

## 口径提醒

QCEW 的就业是在册就业，不是工时；NAICS 722 把餐馆、酒吧、餐饮服务混在一起；州级最低工资忽略纽约市、波特兰、西雅图、湾区等地方最低工资；双向固定效应在交错处理下会有负权重，本章没有跑 Callaway 与 Sant’Anna 或 Sun 与 Abraham 的估计量，只把这个边界写进了正文。p 值按州聚类，51 个州的渐近性质有限，只能当作近似。
