# 终章脚本

终章只用 2020 年 1 月至 2025 年 12 月的公开数据。每个议题一个目录：下载、清洗、画图分开；原始响应留在 `raw/`，清洗后的表在 `data/`，图写到 `docs/public/final-*.png`。所有图内文字为英文，正文为中文。

## 依赖

```sh
python3 -m pip install -r scripts/final/requirements.txt
```

另外需要系统命令 `pdftotext`（poppler）和 `curl`。`/plan` 需要 `fastapi`、`uvicorn`、`pydantic`，仓库的 `lit_operator/data_api.py` 已经提供。

## 运行顺序

```sh
python3 scripts/final/film/fetch_film.py
python3 scripts/final/film/make_film.py

python3 scripts/final/ai/fetch_ai.py
python3 scripts/final/ai/make_ai.py

python3 scripts/final/jobs/fetch_jobs.py
python3 scripts/final/jobs/make_jobs.py

python3 scripts/final/tech/fetch_tech.py
python3 scripts/final/tech/make_tech.py

python3 scripts/final/education/fetch_education.py
python3 scripts/final/education/make_education.py

python3 scripts/final/media/fetch_media.py
python3 scripts/final/media/make_media.py

python3 scripts/final/multiball/simulate.py
python3 scripts/final/multiball/make_multiball.py

python3 scripts/final/community/fetch_community.py
python3 scripts/final/community/simulate_community.py
python3 scripts/final/community/cluster_community.py
python3 scripts/final/community/energy_community.py
python3 scripts/final/community/make_community.py

python3 scripts/final/film/group.py
python3 scripts/final/ai/group.py
python3 scripts/final/jobs/group.py
python3 scripts/final/tech/group.py
python3 scripts/final/education/group.py
python3 scripts/final/media/group.py

python3 scripts/final/eeg/fetch_eeg.py
python3 scripts/final/eeg/analyze_eeg.py
python3 scripts/final/eeg/eeg_model.py
python3 scripts/final/eeg/make_eeg.py

python3 scripts/final/operator/run_plan.py
python3 scripts/final/operator/make_operator.py
```

## 数据来源与口径

访问日期均为 2026 年 12 月 9 日。每个 `fetch_*.py` 顶部也写了同样的说明。

### 电影

- 国家电影局年度发布：`https://www.chinafilm.gov.cn/`，2021 至 2025 年各年 1 月的年度数据稿。
- 2020 年数据：新华社 `https://www.xinhuanet.com/2021-01/01/c_1126936560.htm`。
- 2022 年春节档：国家电影局 `https://www.chinafilm.gov.cn/xwzx/gzdt/202202/t20220208_441247.html`。
- 列：年份、票房（亿元，含服务费）、国产片份额（%）、观影人次（亿）、银幕数（块，年末城市院线）、春节档票房（亿元）。
- 2022 年银幕数未发布，留空，不插值；2020 年春节档停业，写“停业”而不是 0。

### AI 与算力

- IDC 与浪潮信息《2025 年中国人工智能计算力发展评估报告》，PDF：`http://221.179.172.81/images/20250217/25051739782613888.pdf`，图 5。2020 至 2024 年为报告估算实际值，2025 年为预测值 1 037.3 EFLOPS。
- 企业数：2020 年 1 454 家，来自《中国互联网发展报告（2021）》，经新华网 `https://imgs.xinhuanet.com/tech/20250909/53979c0064c04745adbe2a851a568b20/c.html` 转引；2024 年 4 500 家以上，来自工业和信息化部 `https://gxt.hlj.gov.cn/gxt/c107049/202406/c00_31740857.shtml`；2025 年 5 300 家以上，来自中国信息通信研究院，经人民网 `http://finance.people.com.cn/n1/2025/1002/c1004-40576056.html` 转引。
- 投融资没有统一公开月报，本章不拼凑；用算力和企业数回答产业扩张问题，缺口在正文写明。

### 就业

- 中国：国家统计局数据发布库月度序列，接口为 `https://data.stats.gov.cn/dg/website/publicrelease/web/external/stream/esData`。脚本先打开 `https://data.stats.gov.cn/dg/website/page.html` 取得 WAF cookie，再 POST。指标：全国城镇调查失业率、不包含在校生的 16 至 24 岁劳动力失业率、25 至 29 岁劳动力失业率。覆盖 2020 年 1 月至 2025 年 12 月。
- 青年失业率 2023 年 7 月至 11 月暂停发布；2023 年 12 月起为新口径，不包含在校生。脚本保留旧口径 2020 年 1 月至 2023 年 6 月，之后留空，不插值。
- 美国失业率：OECD 月度调和失业率（底层为 BLS）。FRED 在本机网络不可达，脚本先尝试 FRED，失败后回退到 OECD 的 `https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/all?startPeriod=2020-01&format=csvfilewithlabels`。
- 美国职位空缺：BLS JOLTS 年度平均值，2020 年 6 361 千、2021 年 9 984 千、2022 年 11 178 千、2023 年 9 268 千、2024 年 7 660 千、2025 年 7 089 千；表中按年重复，仅作水平参照，不伪装成月度序列。

### 美国科技

- SEC EDGAR companyfacts：`https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`，CIK 为微软 0000789019、Alphabet 0001652044、亚马逊 0001018724、Meta 0001326801、英伟达 0001045810。
- 资本开支标签：微软、Alphabet、Meta 用 `PaymentsToAcquirePropertyPlantAndEquipment`；亚马逊、英伟达用 `PaymentsToAcquireProductiveAssets`。只保留 10-K、年度上下文 350 至 380 天、同一财年最新申报。
- 市值：CompaniesMarketCap 年末市值页面，如 `https://companiesmarketcap.com/microsoft/marketcap/`、`.../alphabet-google/...`、`.../amazon/...`、`.../meta-platforms/...`、`.../nvidia/...`。这是二级聚合，只用于市值面板。
- 芯片管制时间线：2022 年 10 月 7 日、2023 年 10 月 17 日、2024 年 12 月 2 日。正文只写公开政策日期，不把管制当成单一原因。
- 全球份额：TrendForce 2025 年 10 月 30 日新闻稿（英伟达 AI 芯片约 70%）、2026 年 3 月 12 日新闻稿（台积电晶圆代工 70.4%）、2024 年 4 月 8 日报道（3nm 超过 90%），写入 `data/tech_share.csv`。

### 教育

- 中国：教育部 2020 至 2025 年全国教育事业发展统计公报，URL 见 `scripts/final/education/fetch_education.py`。毛入学率、普通本科招生、职业本科招生、高职专科招生从公报文本解析；2020 年只有普通本专科招生 967.45 万。
- 高考报名人数：2025 年 1 335 万、2024 年 1 342 万，来自教育部 `http://www.moe.gov.cn/jyb_xwfb/xw_zt/moe_357/2025/2025_zt10/mtbd/202506/t20250610_1193607.html`；2020 至 2023 年来自新华社、福州新闻网历年报道。数值为教育部公布口径，本章只做锚点。
- 美国：NCES Digest 2025 表 303.70，`https://nces.ed.gov/programs/digest/d25/tables/dt25_303.70.asp`；College Board《Trends in College Pricing and Student Aid 2025》表 CP-2，`https://research.collegeboard.org/media/pdf/Trends-in-College-Pricing-and-Student-Aid-2025-final_1.pdf`。学费已按 2025 年美元调整。
- 在线教育用户数来自中国互联网络信息中心第 45 次与第 47 次《中国互联网络发展状况统计报告》，正文引用 2020 年 3 月的 4.23 亿与 2020 年 12 月的 3.42 亿。
- CFPS 2020、2022 与 CIEFR 家庭教育支出调查需要申请或付费，本章没有把不同口径拼成一条时间序列；正文写明这一缺口。

### 媒体

- 竞选花费：OpenSecrets Cost of Election 与 outside-spending 公开表。页面有 Cloudflare 挑战，脚本从本机不能稳定下载；表中的数值是 2026 年 12 月 9 日从公开表读取的，来源 URL 写在 `data/campaign_finance.csv`。这一点在 README 和正文都写明，不假装是自动下载。
- 广告结构：Wesleyan Media Project 2020 年总统大选总结，`https://mediaproject.wesleyan.edu/2020-summary-032321/`。
- 媒体信任：Pew Research Center 2020 年媒体极化报告、2025 年新闻来源报告、2026 年信任更新；URL 见 `scripts/final/media/fetch_media.py`。
- 极化：Voteview DW-NOMINATE，`https://voteview.com/static/data/out/parties/Sall_parties.csv` 与 `https://voteview.com/static/data/out/members/HSall_members.csv`。参议院用党派中位数表，众议院用议员理想点计算党派中位数。
- 广告投放的 2024 年结构只作正文引用，没有进入图；AdImpact 的微观数据需要付费，缺口在正文说明。

### 多球

- 目标值来自 `data/film.csv` 的年度票房指数，2020 年等于 100。
- 100 个球、24 个季度、四个邻居、权重 0.45、0.20、0.35；十家影院（编号 0、10、20 至 90）在 2022 年起受 35% 的产能削减。
- 模型输出在 `data/multiball.csv`。事实组与反事实组共用初始状态和动作序列，唯一差别是策略球的掩码。

### 社区

- 美国：Census Tract 109.01, Tippecanoe County, Indiana，Census Reporter ACS 2020 至 2024 五年估计，表 B01001、B11001、B19001、B19013、B25003、B25010，`https://censusreporter.org/profiles/14000US18157010901-census-tract-10901-tippecanoe-in/`。
- 中国：天津市静海区朝阳街道金海园社区，社区介绍 `https://www.12371.cn/2023/09/19/ARTI1695117019659653.shtml`；天津市 2024 年统计公报 `https://www.tj.gov.cn/sq/tjgb/202503/t20250324_6890361.html`。
- 两边成年居民都不足 8 192，8 192 是按年龄、收入、住房分布校准的样本规模，不是社区全部人口；中国社区成年居民按常住人口 80% 折算，收入档按天津市人均可支配收入校准，均在正文写明。
- `simulate_community.py` 用 `lit_operator/interact.py` 的 Ball、Action、Table；`cluster_community.py` 用 5 个轨迹特征做确定性 k-means；`energy_community.py` 扫 1 200 个参数点，RBF 拟合能量面。所有模型输出都不是观测。

### 六个 8192 球群体模型

- `scripts/final/group_common.py` 是共享引擎：8192 个球、三或四个动作、softmax、固定低差异序列抽取、24 个 tick。
- `scripts/final/<topic>/group.py` 是薄包装，运行后在 `data/group_<topic>.csv` 写基线/反事实路径，并画 `docs/public/final-<topic>-group.png`。
- 温度：电影 12、AI 20、就业 18、科技 20、教育 15、媒体 25；参数和转移在 `group_common.py` 的 `config()` 里，正文逐项写明。模型不下载新数据，校准参考各议题表格；输出是模型，不是观测。

### 脑电

- MUSIN-G（Music Listening - Genre EEG dataset），OpenNeuro ds003774，版本 1.0.2。机构：印度理工学院甘地讷格尔分校；2021 年；20 名印度被试；12 首歌曲；129 个 EEG 通道；250 Hz；每首约 100 至 132 秒；喜欢与熟悉评分 1 至 5；许可 CC0，可直接公开下载。
- 下载地址：`https://s3.amazonaws.com/openneuro.org/ds003774/`；数据集页面：`https://openneuro.org/datasets/ds003774`。
- 本页下载 3 名被试（sub-001、sub-002、sub-003）共 36 个 session 的 EEG；20 名被试的 240 条评分全部用于模型校准。3 人子集是公开数据的子集，正文写明。
- `fetch_eeg.py` 下载原始 `.set`、事件和行为表；`analyze_eeg.py` 用 MNE 读取、1 至 45 Hz 带通、50 Hz 陷波、Welch 功率谱，计算 theta、alpha、beta、gamma、alpha 不对称和熵；`eeg_model.py` 跑 8192 个虚拟听众的 softmax 模型；`make_eeg.py` 画图。
- 原始 `.set` 下载后约 1.2 GB；交付只保留特征表、示例波形和行为表，原始 `.set` 可重跑 `fetch_eeg.py` 获取。

### 算子

- `run_plan.py` 启动 `uvicorn lit_operator.data_api:app --port 8791`，POST 两张表：国产片与进口片份额的恒等式表；观影人次与票房的六行表。结果在 `data/plan_results.json`。
- 第一张表返回 `imported_tenths = -1*domestic_tenths +1000`；第二张表返回空列表。空列表是边界，不是失败。

## 图

| 文件 | 内容 |
| :-- | :-- |
| `docs/public/final-film-market.png` | 票房、国产片份额、银幕、春节档 |
| `docs/public/final-ai-compute.png` | 智能算力与企业数 |
| `docs/public/final-jobs-labour.png` | 中美失业、青年失业、职位空缺 |
| `docs/public/final-tech-market.png` | 资本开支、市值、英伟达收入 |
| `docs/public/final-education-china.png` | 高考报名、招生、毛入学率 |
| `docs/public/final-education-us.png` | 美国入学与学费 |
| `docs/public/final-media-spending.png` | 竞选花费、外部支出、广告结构 |
| `docs/public/final-media-polarization.png` | 媒体信任与 DW-NOMINATE |
| `docs/public/final-multiball-fan.png` | 100 球事实与反事实 |
| `docs/public/final-community-lines.png` | 社区参与率基线与三个反事实 |
| `docs/public/final-community-clusters.png` | 社区网络与决策簇 |
| `docs/public/final-community-cluster-lines.png` | 按簇分解的参与率 |
| `docs/public/final-community-energy.png` | 1 200 点能量地形 |
| `docs/public/final-film-group.png` | 电影 8192 观众 |
| `docs/public/final-ai-group.png` | AI 8192 企业 |
| `docs/public/final-jobs-group.png` | 就业 8192 劳动者 |
| `docs/public/final-tech-group.png` | 科技 8192 投资者与企业 |
| `docs/public/final-education-group.png` | 教育 8192 家庭 |
| `docs/public/final-media-group.png` | 媒体 8192 选民 |
| `docs/public/final-eeg-waveform.png` | 单个 session 的 EEG 波形与时频 |
| `docs/public/final-eeg-features.png` | beta、alpha 与喜欢程度 |
| `docs/public/final-eeg-decisions.png` | 继续听的基线与三个反事实 |
| `docs/public/final-operator-plan.png` | `/plan` 的恒等式与空结果 |

## 已知缺口

- 2022 年中国银幕数未发布，留空。
- 中国青年失业率 2023 年 7 至 11 月暂停，2023 年 12 月换口径，不插值。
- 美国职位空缺只有年度值，月度图上的阶梯线不是月度观测。
- OpenSecrets 页面有 Cloudflare 挑战，竞选花费为公开表转录，不是脚本自动下载。
- CFPS、CGSS、CIEFR 的微观数据需要申请，本章未把不同口径拼成家庭支出序列。
- AdImpact 的竞选广告微观数据需要付费，正文只引用公开汇总。
