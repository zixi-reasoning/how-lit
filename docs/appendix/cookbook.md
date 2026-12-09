# 食谱

正文只讲科学，材料、火候、步骤收在这里。想复现，按这一页做；不想复现，跳过也不影响阅读。

## 脑电与音乐

材料：MUSIN-G（Music Listening - Genre EEG），印度理工学院甘地讷格尔分校，2021 年；20 名被试，12 首不同风格的歌曲，每首约 100 至 132 秒；129 个 EEG 通道，250 Hz 采样；喜欢与熟悉各 1 至 5 分；CC0 许可；OpenNeuro 数据集 ds003774，地址 `https://openneuro.org/datasets/ds003774`。本页用 3 名被试、36 个 session 的 EEG；20 名被试的 240 条评分用于校准 8192 个虚拟听众。访问日期为 2026 年 12 月 9 日。

处理：1 至 45 Hz 带通，50 Hz 陷波；2 秒窗口做 Welch 功率谱；取 theta 4 至 8、alpha 8 至 13、beta 13 至 30、gamma 30 至 45 赫兹的相对功率；左右半球 alpha 不对称；功率谱熵。脚本在 `scripts/final/eeg/`，运行顺序见该目录的 `README.md`。

模型：8192 个球，softmax，温度 $T=8.0$，24 个 tick，每个 tick 代表 5 秒；动作是继续、跳过、换一首；反事实是小调、慢速、陌生文化符号。结果：alpha 与喜欢 $r=-0.08$，beta 与喜欢 $r=-0.45$，熟悉与喜欢 $r=0.10$；基线继续听 0.45 到 0.67，小调 0.32，慢速 0.41，陌生符号 0.15。

## 六个经济议题

| 议题 | 材料 | 模型 | 脚本 |
| :-- | :-- | :-- | :-- |
| 电影 | 国家电影局 2020 至 2025 年年度数据 | 8192 个观众，$T=12$ | `scripts/final/film/` |
| AI 与算力 | IDC 与浪潮信息、工信部、中国信通院 | 8192 个企业，$T=20$ | `scripts/final/ai/` |
| 就业 | 国家统计局、OECD、BLS | 8192 个劳动者，$T=18$ | `scripts/final/jobs/` |
| 科技市场 | SEC EDGAR、CompaniesMarketCap、TrendForce | 8192 个投资者与企业，$T=20$ | `scripts/final/tech/` |
| 教育 | 教育部、NCES、College Board | 8192 个家庭，$T=15$ | `scripts/final/education/` |
| 媒体 | OpenSecrets、Wesleyan Media Project、Pew、Voteview | 8192 个选民，$T=25$ | `scripts/final/media/` |
| 社区 | Census Reporter、天津统计公报 | 8192 个居民，$T=6$；1200 个参数点做能量地形 | `scripts/final/community/` |
| 多球 | 电影页的清洗表 | 100 个影院，干预 10 家 | `scripts/final/multiball/` |
| 算子 | `lit_operator/data_api.py` | `POST /plan`，精确方程 | `scripts/final/operator/` |

## 通用配方

每个群体模型都是同一条流水线：先把人写成球，一个球一个状态；再写动作和转移；用 softmax 把效用变成概率；同一组初始状态跑两遍，一遍事实，一遍干预；最后画事实与反事实的折线。8192 是 $2^{13}$，一台机器跑得完，又足够大；温度 $T$ 写在每个议题的脚本里，改 $T$ 就能看到随机性怎么变。

原始数据不入库，只保留清洗后的表和脚本；图内文字用英文，图注用中文写清来源与口径。数据来源、URL、访问日期以《配套资源》页为准；这一页给的是做法。

## 说明

食谱不是正文。正文讲“为什么”，食谱讲“怎么做”；正文不放链接，食谱和资源页放。读者可以只看正文，也可以照着食谱跑一遍；跑出来的结果和书里的表、图对得上，说明配方是可复现的。
