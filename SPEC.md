# LIT-M1 — interface spec

One-shot, non-autoregressive text-to-full-song.  The mature pieces are
EnCodec (representation), CLAP2 (the only text encoder, joint 512-d
text/audio space), and the streamed `Reubencf/fma-labeled` dataset.  The
original piece is a **residual velocity codebook** (1 main + 15
residual centers, 16 total by default; `--protos` up to 64) + the LIT
search operator: the tree searches
centers (the denoising equation) at every Euler step.  **No neural
network is used; no clustering is used.**

All paths are under the LIT-M1 repo root.  Use the local venv
`.venv/bin/python` (it has `encodec` and `open_clip_torch`; torch is
inherited from the system site packages).

## Verified facts

- EnCodec 24 kHz: `EncodecModel.encodec_model_24khz()`; frame rate 75 Hz.
  `model.encoder(wav[B,1,T]) -> latent[B,128,T/320]` (full song: T/320
  frames, a 5 s example is 375; full songs are variable length).
  `model.decoder(latent) -> wav[B,1,T]` works directly from the continuous
  latent.  `model.encode(wav) -> [(codes[B,Q,T], scale)]`;
  `model.decode(frames) -> wav`.  `model.set_target_bandwidth(6.0)` gives
  Q=8 codebooks.  No gradients needed for encode/decode.
- CLAP2-small: `open_clip.create_model_from_pretrained(
  "hf-hub:laion/clap2-small-audioxl-s1B")`, `open_clip.get_tokenizer(hub)`.
  512-d joint embeddings, 103.9M params, text is English, audio is
  resampled to 32 kHz, Apache-2.0.  Use `encode_text(tokens, normalize=True)`
  and `encode_audio(preprocessed_audio, normalize=True)`.  Probe result:
  `audio = preprocess()(load_audio(path))` returns a dict
  `{"patches": (152,256), "patch_coord": (152,2), "patch_valid": (152,)}`;
  `model.encode_audio({k: v[None] for k,v in audio.items()}, normalize=True)`
  -> `(1,512)`.  A 3 s sine vs "a clean sine tone" gives cosine ~0.153,
  so calibrate `JUDGE_THRESHOLD` on real data; the CLI must expose it.
- The LIT operator is `lit_operator/lit_world.py` (`LitWorld`,
  `LitAction`); `liblit` is already built at
  `sandbox/lerobot_host/liblit.dylib`.  `FlowWorld` must implement the
  world protocol: `reset/step/key/state/judge/actions/encode/decode/
  sample/suggest`.  `LitWorld.learn(stop_on_win=True)` grows the tree
  until the judge fires; `sess.plan(sess.root_node)` returns the path.

## File ownership (do not edit another agent's files)

- `lit_m1/config.py`, `lit_m1/codec.py`, `lit_m1/clap.py` — done.
- `lit_m1/data.py` — streamed dataset, cache, toy rows.
- `lit_m1/encoding.py` — the 16-hex robot-style schema.
- `lit_m1/codebook.py`, `scripts/build_codebook.py` — the velocity
  codebook (the denoising equation), no NN.
- `lit_m1/search.py`, `lit_m1/generate.py`, `lit_m1/train.py`,
  `scripts/smoke.py` — the LIT search over the codebook, the generation
  CLI, and the complete training pipeline.
- Do NOT modify `lit_operator/` or `sandbox/lerobot_host/`.

## `lit_m1/codec.py`

```python
class EncodecCodec:
    def __init__(self, bandwidth=6.0, device=None)   # device default config.DEVICE
    sr: int                                          # 24000
    frame_rate: int                                  # 75
    def encode_latent(self, wav) -> Tensor[B,128,T]  # wav [B,1,T] or [B,T]
    def decode_latent(self, latent) -> Tensor[B,1,T]
    def encode_codes(self, wav) -> Tensor[B,Q,T]     # Q=8 at 6 kbps
    def decode_codes(self, codes) -> Tensor[B,1,T]
    def codes_to_latent(self, codes) -> Tensor[B,128,T]
    def latent_to_codes(self, latent) -> Tensor[B,Q,T]
```
Use `torch.no_grad()`.  Move to device inside; EnCodec may be happiest on
CPU, so fall back to CPU if MPS errors.

## `lit_m1/clap.py`

CLAP2 only; no other text encoder, no lyric encoder.

Two condition texts, encoded **separately** by CLAP2: (1) description,
(2) lyrics.  The flow sees `cond = cat(desc_emb, lyrics_emb)` -> 1024-d.
For rows with no lyrics, `lyrics_emb` is zeros and `has_lyrics=False`.

```python
class ClapEncoder:
    hub = "hf-hub:laion/clap2-small-audioxl-s1B"
    dim = 512
    def __init__(self, device=None)
    def encode_text(self, texts: list[str]) -> Tensor[B,512]   # normalized
    def encode_pair(self, desc: list[str], lyrics: list[str]) -> tuple[Tensor,Tensor]
        # two independent CLAP encodings; empty lyrics -> zeros
    def encode_audio(self, wav: Tensor[B,1,T], sr=24000) -> Tensor[B,512]
        # mono, resample to 32 kHz, model preprocess, encode_audio(normalize=True)
    @staticmethod
    def similarity(audio_emb, text_emb) -> Tensor[B]  # cosine, both normalized
```
The audio preprocessing API in this model is OpenCLIP's; inspect
`open_clip.audio.io` and `preprocess()` in the installed package and
probe with a sine wave.  If the preprocess transform is awkward, build
the log-mel input exactly as the model card describes or use the
package's helper.  Keep the audio path working for full songs; the judge
uses 30 s windows (up to 3) and averages them.

## The denoising equation is the search object (original core)

The LIT tree is the world model of the ODE.  The velocity field is a
**residual codebook**, built without a neural network and without
clustering:

- Use the **full song** latents `x1`; the initial noise is **pink noise**
  (1/f power), not white Gaussian.  `v = x1 - x0`.
- Time-normalize every `v` to `PROTO_FRAMES` (1500 = 20 s at 75 Hz), so
  songs of any length share one prototype shape.
- `main = mean(v)`; `residual = v - main`.  The codebook is exactly
  **`--protos` centers** (default 16): index 0 = `main`, indices
  1..protos-1 = `main + r_i`.
  The residuals are taken directly from the data (norm-sorted,
  evenly spaced; cycled if fewer tracks), **not k-means**.
- A LIT edge is `(state key, (center index, step scale, branch),
  next key)`.  The Euler update is
  `x += h * step_scale * v_center(T)`; the chosen center is resampled
  from `PROTO_FRAMES` back to the song's `T`.
- The tree is the denoising equation's transition table; the path is a
  numerical solution of `dx/dt = v`; the search finds the path that
  satisfies the CLAP judge.  **No neural network, no clustering.**

## Unified 16-hex encoding (robot-style, mandatory)

Reuse the robot codec at `sandbox/lerobot_host/lit_codec.py` (`Schema`,
`Dim`, `hex16`, `unhex16`); import it by adding `sandbox/lerobot_host`
to `sys.path` — do not copy it.

- **State**: 64 u64 slots -> `Schema.state_words(vec)` ->
  `state_key(words)` -> one 64-bit key -> **16 hex digits**.
  `FlowWorld.key` builds the 64 words and returns `(key, 0)` for
  `lit_key`; the operator sees only the key.
- **C triangle guard/pop**: the host also passes a 64-bit `state_word`
  (sign fingerprint of the quantized 64-dim state) to
  `lit_search_ingest_state` in C.  It computes
  `walk += popcount(state ^ parent.state)` against
  `popcount(state ^ root.state)`, marks detours dead, and applies
  exact-key dominance (a worse duplicate is dead; a better node pops the
  old).  No Python ruler, no hand-written Hamming loop.
- **Action**: `Schema.action_code(vec)` -> one packed u64 -> **16 hex
  digits**.  Split it for the ABI:
  `LitAction.id = code & 0xffffffff`, `LitAction.x = code >> 32`,
  `kind = 0`, `cost = 1`; `decode` reassembles the u64 and calls
  `Schema.action_vec(code)`.
- **Music schema** (`lit_m1/encoding.py`):
  - state dims (64): pooled EnCodec latent summary (mean/std over time,
    ~32 dims), Euler `t`, step index, description embedding summary,
    lyrics embedding summary, `has_lyrics`; pad to 64 with zeros.
  - action dims: velocity prototype index, step scale, branch, reserved
    (8 + 8 + 2 + 2 bits).
  - schema name e.g. `"lit_m1_music_v1"`; the `Schema` folds the schema
    id into the key, so different music schemas never collide.
- The LIT tree stores the same 16-hex key/action as the robot world;
  `generate` logs `key_hex` and `action_hex` for every path step.
- If the encoding cannot be fed as `lit_key` + `lit_action`, it is wrong;
  no raw tensors cross into the operator.

## `lit_m1/search.py`

The original core: Euler flow + LIT strategy search.

```python
class FlowWorld:
    def __init__(self, codec, clap, desc, lyrics, has_lyrics, codebook,
                 steps=None, seconds=None, device=None, threshold=None,
                 step_grid=(...), noise_scale=None)
    # desc/lyrics: the two condition embeddings [512] each; cond is
    # cat(desc, lyrics) [1024].  obs = {"x": [D,T], "t": float,
    # "step": int, "cond": [1024], "desc": [512], "lyrics": [512],
    # "has_lyrics": bool, "noise": [D,T]}
    # T = seconds * 75; reset uses pink noise, not white Gaussian.
    def reset(self) -> obs                 # pink x0, t=0, step=0; set root_key
    def replay(self, noise) -> obs         # reset to a given initial noise
    def step(self, action) -> obs          # Euler: x += h*step_scale*v_center(T)
    def key(self, obs) -> (hi, lo)         # 64 slots -> 64-bit key -> 16 hex
    def actions(self, obs) -> list[action] # (center_index, step_scale, branch)
    def encode(self, action) -> LitAction
    def decode(self, lit_action) -> action
    def sample(self, obs, rng) -> action | None
    def suggest(self, obs, rng) -> action  # nearest center, step_scale=1
    def judge(self, obs) -> (goal, dead)
        # if t<1: (0,0); else decode up to 3 x 30 s windows, CLAP average
    def final_audio(self, obs) -> Tensor[B,1,T]
```
`judge` decodes the latent, encodes the audio with CLAP, and compares
cosine with **both** condition embeddings:
`sim = mean(cos(audio, desc), cos(audio, lyrics))` when lyrics exist,
else `cos(audio, desc)`; `goal = int(sim >= threshold)`.  Cache by key.
Mark dead on NaN/inf.
`generate(...)` runs `LitWorld(world, seed=seed).learn(max_steps=...,
stop_on_win=True, save=False)`, takes
`sess = model.sessions[world.root_key]`,
`path = sess.plan(sess.root_node)`, replays the path from `world.noise`,
decodes, writes a wav, and returns a dict with audio/path/stats/similarity.

## `lit_m1/generate.py`

CLI: `--ckpt` (residual codebook, safetensors), `--text` (description),
`--lyrics` (separate second condition), `--seconds` (generated full-song
length, default 180), `--out`, `--tree-out`, `--steps`, `--max-nodes`,
`--threshold`, `--seed`.  The two texts are encoded separately by CLAP2
and concatenated; they are not merged into one prompt.  There is no
neural network: the tree searches residual centers.  Loads
codec/clap/codebook, runs `search.generate`, writes the wav and the
session tree as **safetensors** (`--tree-out`, default next to the wav);
no JSON artifact.  The stdout summary includes `root_key_hex` and
`path_hex`.

## `lit_m1/data.py`

**Stream** the HF dataset `Reubencf/fma-labeled` (no full download):
`datasets.load_dataset("Reubencf/fma-labeled", split="train",
streaming=True)`.  Verified features: `description` (str), `audio`
(Audio), `lyrics` (str), `genre`, `has_lyrics` (bool), `language`,
`sub_genres`, `mood`, `instruments`, `vocal_type`, `bpm`, `key`,
`time_signature`, `energy_level`, `era_style`, `audio_quality`, `id`,
`title`, `artist`, `duration`, etc.

- Two condition texts, separately: `description` and `lyrics`; encode each
  with CLAP2; `cond = cat(desc[512], lyrics[512])` -> 1024.
  If `lyrics` is empty, use zeros and `has_lyrics=False`.
- **Full song** at 24 kHz (resample from the decoded audio, mono),
  capped at `MAX_SECONDS` (240) only for memory; EnCodec latent
  `[128,T]`, T varies per track.
- `LatentCache.build(..., limit=N)` streams and writes shards with
  `latent` as a **list** of `[128,T]`, `cond [1024]`, `desc [512]`,
  `lyrics [512]`, `has_lyrics` bool, `text` str, under `data/cache/`.
- `--toy` generates 5 s sine/chirp clips with description "a clean sine
  tone" and empty lyrics, so the smoke runs without the HF stream.
- The HF dataset already has lyrics; FMA-small download is not used.
- Verified first row (streaming): `row["audio"]` is a dict with
  `path`, `array`, `sampling_rate`; the array can be long
  (`(7090559,)`, float64, 48 kHz, ~147 s), and `duration` may be 0.
  Use the whole array (cap at MAX_SECONDS), then resample to 24 kHz.
  The first row is instrumental (`has_lyrics=False`, empty lyrics);
  other rows have lyrics.

## `lit_m1/train.py` (complete training)

Stages `data | codebook | tree | all`; no NN, no JSON; model artifacts
are safetensors.

- **data**: stream the full songs, cache EnCodec latents + CLAP
  conditions (tqdm progress) under `data/cache/` (internal `.pt`).
- **codebook**: `--protos` residual centers (1 main + protos-1
  residuals, default 16) from `v = x1 - pink_noise(x0)`; save
  `checkpoints/m1_codebook.safetensors`.
- **tree**: optional Euler rollout (default **0 steps**: flow matching
  trains directly on pairs `v = x1 - x0`, no integration).  With
  `--tree-steps N > 0`: for each song, `x0 = pink noise`,
  `x_t = (1-t)x0 + t x1`, pick the best codebook center for `v`, run N
  Euler steps, and ingest every edge into a `LitWorld` session with the
  C `state_word` (so the C triangle guard and exact-key pop run).  Save
  each session as `checkpoints/trees/<prefix><key16>.safetensors`.
- `--toy --limit N` builds a no-dataset run for smoke tests.

## `scripts/smoke.py`

End-to-end toy smoke, no dataset download:
1. sine/chirp 3 s -> EnCodec encode/decode; assert shapes.
2. CLAP text/audio embeddings; print cosine.
3. Residual codebook from toy sine latents (1 main + 15 residuals).
4. 16-hex encoding check.
5. FlowWorld + LitWorld.learn for a few nodes; plan; decode; save wav.
Print PASS/FAIL per stage; exit non-zero on failure.

## README.md

Explain: one-shot non-autoregressive full-song flow; pink noise; CLAP2
joint embedding is the only text encoder and the judge; EnCodec is the
representation; the streamed `Reubencf/fma-labeled` dataset provides
description + lyrics; the original core is a residual codebook (1 main
+ 15 residuals, no clustering) + LIT search over the denoising
equation.  State the limitations honestly: CLAP English-only, long
lyrics truncated, singing is not guaranteed, 30 s judge windows, small
prototype.
