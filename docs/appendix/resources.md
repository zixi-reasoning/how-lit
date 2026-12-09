# 配套资源

正文里不出现链接，也不出现文件夹；所有地址、数据、脚本、图都收在这里。访问日期除特别注明外，均为 2026 年 12 月 9 日。

## 怎么用

数据、脚本、图是一套配套资源。正文说“见配套资源”，指的就是这一页。

想跑某一章：按下面的表找到对应的脚本目录，先读该目录的 `README.md`，再按顺序运行。正文不写“运行哪个文件夹下的哪个文件”，只说“运行配套资源”。

原始数据不入库；清洗后的表在各卷的 `data/` 下，图在 `docs/public/` 下。仓库只保留清洗表、脚本、图和书稿。

## 第一章 政治经济学

| 章 | 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- | :-- |
| 斯密 | 英格兰国民收入、价格、工资、地租与人口，1209 至 1869；22 种国内农产品价格，1500 至 1914 | Gregory Clark, UC Davis | `https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/England%20NNI%20-%20Clark%20-%202015.xlsx`；`https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/farm2002.xls` | `scripts/vol1/` |
| 李嘉图 | 同上 | Gregory Clark, UC Davis | 同上 | `scripts/vol1/` |
| 马克思 | A Millennium of Macroeconomic Data for the UK | Bank of England | `https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx` | `scripts/vol1/` |
| 计算争论 | UK Input-Output Analytical Tables, 2019 | Office for National Statistics | `https://www.ons.gov.uk/file?uri=%2Feconomy%2Fnationalaccounts%2Fsupplyandusetables%2Fdatasets%2Fukinputoutputanalyticaltablesdetailed%2F2019%2Fnasu1719pr.xlsx` | `scripts/vol1/` |

## 第二章 微观

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 平均周工资与消费者价格指数 | Bank of England | `https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx` | `scripts/vol2/` |
| 22 种国内农产品价格，1500 至 1914 | Gregory Clark, UC Davis | `https://faculty.econ.ucdavis.edu/faculty/gclark/English%20Data/farm2002.xls` | `scripts/vol2/` |

## 第三章 宏观

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| A Millennium of Macroeconomic Data for the UK | Bank of England | `https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx` | `scripts/vol3/` |
| Real Gross Domestic Product（GDPCA） | U.S. Bureau of Economic Analysis，经 FRED 发布 | `https://fred.stlouisfed.org/series/GDPCA` | `scripts/vol3/` |

## 第四章 博弈论与机制设计

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| Tennis Abstract Match Charting Project，男子 2020 年代逐分数据 | Jeff Sackmann | `https://github.com/JeffSackmann/tennis_MatchChartingProject` | `scripts/vol4/` |

## 第五章 打字球

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 私营餐饮业就业（NAICS 722），2017 至 2025 | U.S. Bureau of Labor Statistics, QCEW | `https://data.bls.gov/cew/data/api/2024/a/industry/722.csv` | `scripts/vol5/` |
| 州最低工资历史表，1968 至 2024 | U.S. Department of Labor | `https://www.dol.gov/agencies/whd/state/minimum-wage/history` | `scripts/vol5/` |

## 实战

### 电影与文化产业

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 2020 至 2025 年年度票房、银幕数、观影人次、国产片份额 | 国家电影局 | `https://www.chinafilm.gov.cn/` | `scripts/final/film/` |
| 2020 年票房数据 | 新华社 | `https://www.xinhuanet.com/2021-01/01/c_1126936560.htm` | `scripts/final/film/` |

### AI 与算力

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 智能算力规模 | IDC 与浪潮信息 | `http://221.179.172.81/images/20250217/25051739782613888.pdf` | `scripts/final/ai/` |
| AI 企业数量 | 工业和信息化部、中国信通院 | 经人民网转引，见正文数据表 | `scripts/final/ai/` |

### 就业与失业

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 城镇调查失业率、16 至 24 岁青年失业率 | 国家统计局 | `https://data.stats.gov.cn/` | `scripts/final/jobs/` |
| 美国失业率（月度调和序列） | OECD，底层为 BLS | `https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/all?startPeriod=2020-01&format=csvfilewithlabels` | `scripts/final/jobs/` |
| JOLTS 职位空缺 | U.S. Bureau of Labor Statistics | `https://www.bls.gov/jlt/` | `scripts/final/jobs/` |

### 科技市场与算力霸权

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 科技巨头财务数据 | SEC EDGAR companyfacts | `https://data.sec.gov/api/xbrl/companyfacts/` | `scripts/final/tech/` |
| 市值 | CompaniesMarketCap | `https://companiesmarketcap.com/` | `scripts/final/tech/` |
| 全球算力份额 | TrendForce | 三篇公开稿，见 `scripts/final/data/tech_share.csv` | `scripts/final/tech/` |

### 教育与文化资本

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 高考报名、招生、毛入学率 | 教育部 | `https://www.moe.gov.cn/jyb_sjzl/sjzl_fztjgb/` | `scripts/final/education/` |
| 美国本科在校生 | NCES Digest of Education Statistics 2025，表 303.70 | `https://nces.ed.gov/programs/digest/d25/tables/dt25_303.70.asp` | `scripts/final/education/` |
| 学费与奖助 | College Board | `https://research.collegeboard.org/media/pdf/Trends-in-College-Pricing-and-Student-Aid-2025-final_1.pdf` | `scripts/final/education/` |
| CFPS、CGSS、CIEFR 微观数据 | 北京大学、中国人民大学等 | 需申请，正文已说明缺口 | `scripts/final/education/` |

### 文化传播与美国两党政治

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| 竞选经费与暗钱 | OpenSecrets | `https://www.opensecrets.org/` | `scripts/final/media/` |
| 竞选广告投放 | Wesleyan Media Project | `https://mediaproject.wesleyan.edu/2020-summary-032321/` | `scripts/final/media/` |
| 媒体信任与党派分化 | Pew Research Center | `https://www.pewresearch.org/` | `scripts/final/media/` |
| 投票与极化 | Voteview | `https://voteview.com/` | `scripts/final/media/` |

### 社区：两个居民区的群体决策

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| Census Tract 109.01, Tippecanoe County, Indiana | Census Reporter，ACS 2020 至 2024 五年估计 | `https://censusreporter.org/profiles/14000US18157010901-census-tract-10901-tippecanoe-in/` | `scripts/final/community/` |
| 天津市静海区朝阳街道金海园社区 | 12371 党建网 | `https://www.12371.cn/2023/09/19/ARTI1695117019659653.shtml` | `scripts/final/community/` |
| 天津市 2024 年居民人均可支配收入 | 天津市统计局 | `https://www.tj.gov.cn/sq/tjgb/202503/t20250324_6890361.html` | `scripts/final/community/` |

### 脑电、音乐与情绪

| 数据 | 机构 | 地址 | 脚本 |
| :-- | :-- | :-- | :-- |
| MUSIN-G（Music Listening - Genre EEG），20 名被试、129 通道、250 Hz、2021 年，CC0；本页用 3 名被试、36 个 session 的 EEG 与 20 名被试的 240 条评分 | 印度理工学院甘地讷格尔分校 | `https://openneuro.org/datasets/ds003774` | `scripts/final/eeg/` |

### 多球与算子

| 资源 | 说明 | 脚本 |
| :-- | :-- | :-- |
| 多球反事实 | 100 个影院球，基于电影页的清洗表 | `scripts/final/multiball/` |
| 算子讲解 | `POST /plan`，基于 `lit_operator/data_api.py` | `scripts/final/operator/` |

## 运行顺序

每一卷的脚本目录下都有一份 `README.md`，写了依赖、运行顺序、数据来源和缺失值处理。通用顺序是：先抓数据，再清洗，再建模，最后画图。不要跳步；跳步会让图和表对不上。

## 图和表

所有图在 `docs/public/` 下，按卷和议题命名；图内文字为英文，图注为中文。状态表、路径表、轮次表由脚本生成，不手工编辑；改一个参数，重跑脚本，表和图一起变。

## 说明

原始数据不入库，只保留清洗后的表和脚本。数据来源、口径、缺失值处理写在每卷的 `README.md` 和正文的数据表后面；正文不再重复 URL。
