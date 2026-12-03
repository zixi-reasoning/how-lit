# LIT-M1

One-shot, non-autoregressive text-to-full-song.  **Pink noise** goes
through an Euler flow matching ODE to a full-song EnCodec latent; the LIT
search operator searches the denoising equation (residual center + step)
at every Euler step.  **CLAP2 is the only text encoder**: its joint
512-d text/audio space is both the condition and the judge.

## What is ours, what is mature

| Part | Role | Source |
|---|---|---|
| EnCodec 24 kHz | audio representation / decoder | Facebook (mature) |
| CLAP2-small | joint text+audio embedding, judge | LAION (mature) |
| `Reubencf/fma-labeled` | streamed audio + description + lyrics | HF (mature) |
| **residual codebook** | 1 main + 15 residual centers (16 total; --protos 32/64), no clustering | **original core** |
| **LIT strategy search** | searches center / step / branch at every Euler step | **original** |

The flow is a single ODE integration (one-shot) over the **full song**:
no autoregression, no 5 s crop, no frame-boundary tofu.  The velocity
field is a residual codebook built from full-song data pairs; the LIT
tree stores `(state key, velocity action, next state key)`.  The path to
a goal is a numerical solution of the denoising equation; the final
latent is decoded once by EnCodec.  **No neural network is used.**

## Quickstart

```sh
cd LIT-M1
bash scripts/setup.sh              # local .venv (reuses system torch)
.venv/bin/python scripts/smoke.py  # no FMA download needed
```

## Training

The complete pipeline is `lit_m1/train.py` (no neural network, no JSON;
**model artifacts are safetensors**):

```sh
# data -> residual codebook -> LIT tree, one run
.venv/bin/python lit_m1/train.py --stage all --limit 300 --rebuild

# or stage by stage
.venv/bin/python lit_m1/train.py --stage data     --limit 300 --rebuild
.venv/bin/python lit_m1/train.py --stage codebook  # checkpoints/m1_codebook.safetensors
.venv/bin/python lit_m1/train.py --stage tree      # checkpoints/trees/m1_<16hex>.safetensors
```

- Codebook: 16 centers (1 main + 15 residuals; `--protos 32/64` if wanted), `checkpoints/m1_codebook.safetensors`.
- LIT tree: one C session per training song, `checkpoints/trees/m1_<16hex>.safetensors`.
- The latent cache under `data/cache/` is internal `.pt` data; the model
  artifacts are safetensors, and no JSON checkpoint is written.

The dataset has **two condition texts per track**: `description` and
`lyrics`.  They are encoded by CLAP2 **separately** and concatenated into
a 1024-d condition; they are not merged into one prompt.  For tracks
without lyrics the lyrics embedding is zeros.

Generate with two separate conditions (tree saved as safetensors, no JSON):

```sh
.venv/bin/python lit_m1/generate.py \
    --ckpt checkpoints/m1_codebook.safetensors \
    --text "warm lo-fi hip hop with vinyl crackle and mellow piano" \
    --lyrics "late night, the city hums, I leave the porch light on" \
    --seconds 180 --out outputs/m1.wav
# -> outputs/m1.wav + outputs/m1.safetensors (the session tree)
```

## Architecture

```
description ──CLAP2──► desc[512]  ─┐
lyrics      ──CLAP2──► lyrics[512]┴─► cond[1024] ─┐
                                                   v
pink noise x0 ──Euler flow──► x1[128,T] ──EnCodec──► full song
                    ^                (T = full length)
                    │ residual center + step scale + branch
              LIT search tree (the denoising equation)
                    │
              judge: CLAP audio · (description, lyrics), 30 s windows
```

- State: 64 u64 slots (full-song EnCodec latent summary + Euler time +
  step + description/lyrics summaries); the key is one 64-bit value
  printed as **16 hex digits**.
- Action: residual center (1 main + 15 residuals = 16 by default) + step scale,
  packed into one u64 and printed as **16 hex digits**; the operator sees
  only `lit_key` + `lit_action`.
- Transition: one Euler step with the chosen residual center, resampled
  to the full-song length.
- Judge: cosine similarity between the generated audio's CLAP embedding
  and both condition embeddings, averaged over up to 3 × 30 s windows
  (one line of IF).
- Open set: the tree samples one new center/step action per expansion;
  the **C operator** applies the Hamming triangle guard and the
  exact-key dominance pop (no Python ruler).

## Limits

- CLAP2 text is English-only; long lyrics are truncated by the text
  tower.  The dataset provides lyrics as a second condition, so the flow
  can learn vocal-like audio, but intelligible singing is not guaranteed;
  a dedicated vocal model would be needed for that.
- The HF dataset is streamed (`datasets` streaming); latent caching walks
  the stream once and writes shards of **full songs**.  Use a small
  `--limit` first; the default build wants at least as many tracks as
  residual threads (`--protos`) so they are distinct.
- Tracks are capped at `MAX_SECONDS` (240 s) only to bound memory; there
  is no 5 s crop.
- CLAP was trained on clips up to ~30 s, so the judge averages 30 s
  windows over the full song; long-range structure beyond the windows is
  not directly judged.
- This is a small research prototype, not a production text-to-music
  model.  Quality depends on the residual codebook and the streamed
  subset.
- The product tree `lit_operator/` stays C-only; this project is a host
  under `sandbox/` and is not part of the product tree.
