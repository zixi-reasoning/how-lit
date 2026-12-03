# LIT-M1 — interface spec (basic flow matching + LIT operator)

最基础的欧拉流匹配 + LIT 世界模型算子。数据：CLAPv2/MusicCaps（HF 流式）。

## Flow

- 样本：10 秒 clip 的 EnCodec latent `x1 ∈ R^{128×T}`（T = 75·秒）；源
  `x0 = pink_noise(128×T)`；目标 `v = x1 - x0`。
- 训练 = 直接回归（0 步欧拉）：把 `v` 时间归一到 `PROTO_FRAMES=1500`
  （20 s），统计条件均值：
  - 全局场 `global`；
  - 每条 `caption` 描述一个场 `text[desc]`。
- 没有码本、残差中心、CTC、流式上下文、自举、分桶。

## Operator

- `FlowWorld`：state = (x, t, step, CLAP desc)；action = (速度场 index,
  1.0, branch)；step = `x ← x + h·v_field`；`t ← t + h`；
  goal = `t ≥ 1`（非有限判死）。
- action 集：`[描述场, 全局场]`，标准欧拉步（step scale 固定 1.0）。
- 搜索：`LitWorld.learn(stop_on_win=True)`；从粉噪根到 t=1 的第一个
  路径就是程序；回放路径、解码。
- IF：CLAP 文本/音频余弦只在停机后报告，不参与搜索、无阈值。

## 数据

- HF `CLAPv2/MusicCaps`，`split=train`，streaming；5352 条 10 秒 clip，
  10 个 parquet shard，9.8 GB。
- 字段：`audio`（10 秒 WAV）、`caption`（人工描述）；描述 = `caption`。
  备用 FMA：`tags` / `genres` / `instrumental`。
- 加载：`datasets.load_dataset(..., streaming=True)` 默认流式。
- 国内镜像：`--hf-endpoint https://hf-mirror.com`。

## CLI

```sh
.venv/bin/python scripts/flow_match.py build --limit 500 --device cuda
.venv/bin/python scripts/flow_match.py gen --text "..." --seconds 30 \
    --device cuda --out outputs/flow.wav
```

## 检查点

- `checkpoints/flow_fields.pt` — `{"global": 128×1500, "text": {desc:
  {"v": 128×1500, "emb": 512, "count": int}}, "proto_frames": 1500}`

## 环境

- `ssh lit-gpu`；仓库 `/root/LIT-M1`；venv 已钉 torch 2.8.0 等。
- `source /etc/network_turbo` 用于 HF；直连超时走 hf-mirror。
