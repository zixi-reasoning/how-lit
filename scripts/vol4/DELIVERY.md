# 第四部交付说明

日期：2026-12-09。

## 字数

用 `python3 scripts/vol4/count_words.py` 统计，正则 `[\u4e00-\u9fff]`，只数汉字，不含标点、数字、英文和代码。

| 页面 | 汉字数 |
| :-- | --: |
| 纳什：均衡点（第四部） | 14477 |

正文没有第一人称复数代词，没有 Unicode 箭头，没有施工标记；正文半角标点检查为 0，半角标点只出现在数学、代码、Markdown 表格分隔符和链接里。

## 数据来源

访问日期：2026-12-09。原始文件不入库，放在 `scripts/vol4/raw/`，由 `scripts/vol4/.gitignore` 忽略；聚合表在 `scripts/vol4/data/`。

| 数据集 | 发布者 | URL | 用到的列 | 年份 |
| :-- | :-- | :-- | :-- | :-- |
| Match Charting Project, men's point-by-point data, 2020s | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-points-2020s.csv | `match_id`、`Pt`、`Svr`、`1st`、`2nd`、`PtWinner` | 2020-2026 |
| Match Charting Project, men's match metadata | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-matches.csv | `Player 1`、`Player 2`、`Date`、`Surface`、`Pl 1 hand`、`Pl 2 hand` | 2020-2026 |
| Match Charting Project, serve-direction totals | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-stats-ServeDirection.csv | 仅作解析交叉检查 | 2020-2026 |
| Match Charting Project, data dictionary | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/data_dictionary.txt | 列定义 | — |

数据采用 CC BY-NC-SA 4.0 许可。清洗口径、缺失值处理和样本量写在正文“自己动手”一节和 `scripts/vol4/README.md` 里。没有插值，没有补造，没有模拟。

## 图

全部由 `scripts/vol4/make_figures.py` 生成，图中文字为英文，文件在 `docs/public/`。

- `vol4-pd-matrix.png`：囚徒困境的 2×2 收益矩阵热力图。
- `vol4-pennies-br.png`：猜硬币的最优反应与混合均衡。
- `vol4-tennis-payoff.png`：网球发球与接发的 3×3 收益矩阵热力图。
- `vol4-tennis-evidence.png`：发球方向的得分率、使用率与选手后悔值分布。

## 脚本

运行顺序：

```sh
python3 scripts/vol4/fetch_data.py
python3 scripts/vol4/build_dataset.py
python3 scripts/vol4/games.py
python3 scripts/vol4/make_figures.py
python3 scripts/vol4/count_words.py
```

依赖：`pandas`、`numpy`、`matplotlib`、`scipy`。详见 `scripts/vol4/README.md`。

状态转移表由 `scripts/vol4/games.py` 生成；网球数据表和均衡由 `scripts/vol4/build_dataset.py` 生成。章节里的表是脚本输出的副本，重跑脚本会得到同样的数字。

## 口径提醒

- 网球数据是志愿记录，不是随机样本；大赛和名将的比赛被记录得更多。
- 3×3 矩阵是简化形式，接发落点受发球角度约束；均衡频率只能当作基准，不能当作因果预测。
- 发球方向收益按“尝试”算，未接回率按“进区”算；两个分母不同。
- 第二价格、第一价格、迈尔森保留价和 Gale 与 Shapley 的表是模型例子，不是数据。
