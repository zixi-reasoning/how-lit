# LIT-M1

最基础的流匹配 + LIT 世界模型算子。数据是 **CLAPv2/MusicCaps**
（HF 流式），每条 = 10 秒音乐 clip + 人工 `caption` 描述。

    x0 ~ 粉噪(128 × T)        # 源
    x1                        # EnCodec latent
    v  = x1 - x0              # 流匹配目标
    x  ← x + h · v            # 纯欧拉，t → 1

训练就是直接回归（0 步欧拉）：速度场是 `v` 在描述条件下的均值——
全局一条场、每条描述一条场。没有码本、残差中心、CTC、流式上下文、
自举。

推理是 LIT 算子：`FlowWorld` 把描述场 / 全局场作为 action，标准欧拉步，
从粉噪根搜索到 `t = 1` 停机；路径就是程序，回放解码。CLAP 相似度只在
停机后作为 IF 报告，不参与搜索。

## 数据

`CLAPv2/MusicCaps`：5352 条 10 秒音乐 clip + 人工 `caption`，10 个
parquet shard，共 9.8 GB。`datasets` 流式读取；`--limit` 控制先看多少条。
`build` 直接 `datasets.load_dataset(..., streaming=True)` 默认流式，不整盘
下载。国内直连超时就加 `--hf-endpoint https://hf-mirror.com`。

## 构建速度场

```sh
cd /root/LIT-M1
source /etc/network_turbo 2>/dev/null

HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=300 \
  .venv/bin/python scripts/flow_match.py build \
    --limit 500 --device cuda
```

- 每条 clip：解码 PCM → EnCodec latent `x1` → `x0` 粉噪 → `v = x1 - x0`
  → 时间归一到 `PROTO_FRAMES`（20 s）→ 累加到全局场和该 `caption` 描述场
  （FMA 的 tags/genres 仍在，作为备用数据源）。
- 保存 `checkpoints/flow_fields.pt`；`--save-every N` 可每 N 首快照。
- `--limit 0` 表示读全部 5352 条（9.8 GB）；每条 caption 一个场，
  全量 `flow_fields.pt` 约 4 GB，先 `--limit 500`（约 0.4 GB）就够跑通。

## 生成

```sh
.venv/bin/python scripts/flow_match.py gen \
  --text "classical piano" --seconds 30 --device cuda \
  --out outputs/classical30.wav
```

- 文本提示走 CLAP，选最近的描述速度场（无阈值）；CLAP 相似度只在停机后
  报告。
- `FlowWorld` 暴露 [描述场, 全局场] 两个 action；每步标准欧拉
  `x ← x + h·v`，LIT 搜索到 `t=1` 停机；路径就是欧拉程序，回放、解码。
- `--steps 32`（`EULER_STEPS`）；`--max-nodes` 是搜索预算；没有路径就
  如实返回，不编动作。

## 检查点

- `checkpoints/flow_fields.pt` — `{"global": 128×1500, "text": {desc:
  {"v": 128×1500, "emb": 512, "count"}}, "proto_frames": 1500}`

## 目录

- `scripts/flow_match.py` —— `build`（流式 FMA → 速度场）+ `gen`（算子搜索 → wav）
- `lit_m1/` —— FMA 流式解码、EnCodec、CLAP、16-hex 编码、粉噪、配置
- `lit_operator/` —— LIT C 核心与 `lit_world.py` 绑定（世界模型算子）
