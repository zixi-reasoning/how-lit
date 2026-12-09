# scripts/vol4

第四部《博弈论与机制设计》的数据、博弈表与图。正文里的每一个数据数字都可以从公开数据重跑；原始文件不入库，聚合表和图由脚本生成。

## 依赖

Python 3.10 以上，另需：

```sh
python3 -m pip install pandas numpy matplotlib scipy
```

## 运行顺序

在仓库根目录执行：

```sh
python3 scripts/vol4/fetch_data.py
python3 scripts/vol4/build_dataset.py
python3 scripts/vol4/games.py
python3 scripts/vol4/make_figures.py
python3 scripts/vol4/count_words.py
```

每一步的作用：

1. `fetch_data.py`：把四个原始文件下载到 `scripts/vol4/raw/`。原始文件不入库，`raw/` 已在本目录的 `.gitignore` 里。
2. `build_dataset.py`：解析逐分数据，生成 `data/serve_summary.csv`、`serve_by_court.csv`、`serve_by_surface.csv`、`payoff_matrix.csv`、`player_summary.csv`，以及 `out/summary.json`。
3. `games.py`：生成囚徒困境的偏离表、猜硬币的循环表、第二价格拍卖的报价表、Gale 与 Shapley 的延迟接受轨迹，写到 `out/*.md`。
4. `make_figures.py`：画四张图，写到 `docs/public/vol4-*.png`；图中文字一律英文。
5. `count_words.py`：统计本章汉字数，并检查“我们”、Unicode 箭头、施工标记和正文半角标点，写到 `out/word_counts.json`。

## 数据来源

访问日期：2026-12-09。原始文件只放在本地，不提交。

| 文件 | 数据集 | 发布者 | URL |
| :-- | :-- | :-- | :-- |
| `charting-m-points-2020s.csv` | Match Charting Project, men's point-by-point data, 2020s | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-points-2020s.csv |
| `charting-m-matches.csv` | Match Charting Project, men's match metadata | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-matches.csv |
| `charting-m-stats-ServeDirection.csv` | Match Charting Project, serve-direction totals | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/charting-m-stats-ServeDirection.csv |
| `data_dictionary.txt` | Match Charting Project, data dictionary | Tennis Abstract, Jeff Sackmann | https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/data_dictionary.txt |

数据采用 CC BY-NC-SA 4.0 许可。引用时注明 Tennis Abstract Match Charting Project。

## 列、单位与清洗

分分表一行是一分。正文用到的列：

| 列 | 含义 | 单位或取值 |
| :-- | :-- | :-- |
| `match_id` | 比赛编号 | 字符串 |
| `Pt` | 第几分 | 整数 |
| `Svr` | 谁发球 | 1 或 2 |
| `1st` | 第一发编码 | 字符串；首位 4 外角、5 追身、6 内角 |
| `2nd` | 第二发编码 | 字符串；第一发进区时为空 |
| `PtWinner` | 这一分谁赢 | 1 或 2 |

比赛表用到 `Player 1`、`Player 2`、`Date`、`Surface`、`Pl 1 hand`、`Pl 2 hand`。持拍手用来把接发落点从“右手选手的正手侧”翻译成“发球人的正手侧或反手侧”。

清洗规则：

- 只保留第一发。第二发是另一个决策，混在一起会污染估计。
- 只保留发球方向已知的第一发；编码为 0 或缺失的剔除。
- 只保留常规局。抢七的比分是数字，没有 deuce 与 ad 的左右半区，剔除。
- 只保留持拍手已知的选手。
- 发球失误仍然算一次发球尝试。发球方向在球是否进区之前就已选定；剔除失误会高估风险大的方向。
- 发球方向缺失的整条剔除；接发落点缺失的保留在发球尝试和进区的分母里，不进入 3×3 矩阵的条件概率；ACE 和接发球没碰到算发球人赢，不算接发落点。
- 没有插值，没有补造，没有模拟。

## 输出

- 聚合表：`scripts/vol4/data/*.csv`。
- 博弈表与摘要：`scripts/vol4/out/*.md`、`scripts/vol4/out/summary.json`。
- 图：`docs/public/vol4-pd-matrix.png`、`vol4-pennies-br.png`、`vol4-tennis-payoff.png`、`vol4-tennis-evidence.png`。

## 口径与缺口

- MCP 是志愿记录，不是随机样本；大赛和名将的比赛被记录得更多，早期比赛被记录得更少。方向性的结论比较稳，精确的点估计会受影响。
- 3×3 矩阵是一个简化形式：它把不同选手、场地、比分和对手平均掉了。接发落点也不是自由选择，受发球角度的物理约束；因此均衡频率只能当作基准，不能当作因果预测。
- 发球方向的收益按“尝试”算，分母包含失误；未接回率按“进区”算。两个分母不同，正文里分别说明。
- 3×3 矩阵的条件概率只用接发落点已知的样本；落点未知的 3.5% 按已知分布处理，这是一个假设。
- 第二价格、第一价格、迈尔森保留价和 Gale 与 Shapley 的表是模型例子，不是数据；它们由 `games.py` 生成，数字固定，不依赖原始文件。
