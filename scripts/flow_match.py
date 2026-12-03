#!/usr/bin/env python3
"""Basic flow matching + the LIT operator, on FMA (streamed).

The model is the most basic Euler flow:

    x0 ~ pink_noise(128 × T)      # source
    x1                                   # data latent (EnCodec)
    v  = x1 - x0                         # flow-matching target
    x  <- x + h · v                      # pure Euler, t -> 1

Training is the direct regression (0 Euler steps): the velocity field
is the conditional mean of v given the text description.  There is no
codebook, no residual centers, no CTC, no streaming context, no
self-bootstrap.

The LIT operator is the inference engine.  A `FlowWorld` exposes the
description velocity field and the global field as actions; the step is
the standard Euler step `x <- x + h*v`.  The operator searches the tree
from the pink-noise root to the t = 1 halt; the path is the program.  The
prompt's CLAP similarity is a post-halt IF, never a search threshold.

Data: ``CLAPv2/MusicCaps`` streamed from the Hub (5,352 ten-second
clips, 10 parquet shards, 9.8 GB; ``--limit`` clips at a time).  The
human ``caption`` is the description (FMA tags/genres are the fallback).

    # 1. build the description-conditioned velocity fields
    .venv/bin/python scripts/flow_match.py build --limit 2000 --device cuda

    # 2. generate with the operator
    .venv/bin/python scripts/flow_match.py gen \
        --text "classical piano" --seconds 30 --device cuda
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import av  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:  # progress bars; the remote venv has tqdm
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from lit_m1 import config, encoding  # noqa: E402
from lit_m1.clap import ClapEncoder  # noqa: E402
from lit_m1.codec import EncodecCodec  # noqa: E402
from lit_m1.noise import pink_noise  # noqa: E402

if str(config.LIT_OPERATOR) not in sys.path:
    sys.path.insert(0, str(config.LIT_OPERATOR))
from lit_world import LitAction, LitWorld  # noqa: E402

U64 = (1 << 64) - 1
FIELDS = config.CKPT / "flow_fields.pt"


# ---------------------------------------------------------------- data
def _decode_audio(data):
    """MusicCaps / FMA audio -> 24 kHz mono float32 via PyAV."""
    raw = data.get("bytes") if isinstance(data, dict) else data
    if raw is None and isinstance(data, dict):
        path = data.get("path")
        if path:
            raw = Path(path).read_bytes()
    if not raw:
        return None
    try:
        with av.open(io.BytesIO(bytes(raw))) as c:
            st = next(s for s in c.streams if s.type == "audio")
            rs = av.AudioResampler(format="fltp", layout="mono",
                                   rate=config.SR)
            parts = []
            for fr in c.decode(st):
                for f in rs.resample(fr):
                    parts.append(f.to_ndarray().reshape(-1).astype(np.float32))
        return np.concatenate(parts) if parts else None
    except Exception as exc:
        print(f"decode audio failed: {exc}", flush=True)
        return None


def _desc(row):
    """MusicCaps description: the human caption."""
    return str(row.get("caption") or "music").strip()[:300]


def _resample(v, frames):
    if v.shape[-1] == frames:
        return v
    return F.interpolate(v[None].float(), size=int(frames), mode="linear",
                         align_corners=False)[0]


def _save(fields, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(fields, str(path))
    print(f"fields saved: {path} ({len(fields.get('text') or {})} desc)",
          flush=True)


def _progress(total, desc, unit):
    if tqdm is None:
        return None
    return tqdm(total=(int(total) if total else None), desc=desc,
                unit=unit, dynamic_ncols=True, smoothing=0.05)


def build(args):
    """Stream the captioned dataset; accumulate v = x1 - pink_noise."""
    from datasets import Audio, load_dataset
    ds = load_dataset(args.hf_dataset, split=args.hf_split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    codec = EncodecCodec(device=args.device)
    clap = ClapEncoder(device=args.device)
    D = int(codec.dim)
    P = int(args.proto_frames)
    gsum = torch.zeros(D, P)
    gcnt = 0
    text: dict[str, dict] = {}
    tracks = 0
    stream_seconds = 0.0
    print(f"build: {args.hf_dataset} limit={args.limit or 'all'} "
          f"P={P} device={args.device}", flush=True)
    bar = _progress(args.limit or None, "FMA", "track")
    if bar is not None:
        bar.set_postfix_str("waiting for first shard")
    try:
        for row in ds:
            pcm = _decode_audio(row.get("audio"))
            if pcm is None or pcm.size < config.SR:
                continue
            if args.max_seconds:
                pcm = pcm[:int(args.max_seconds * config.SR)]
            wt = torch.from_numpy(pcm[None, None]).to(args.device)
            x1 = codec.encode_latent(wt)[0]                 # (D, T)
            if x1.shape[-1] < 2:
                continue
            x0 = pink_noise(tuple(x1.shape), args.device, config.NOISE_SCALE)
            v = _resample(x1 - x0, P).detach().float().cpu()
            desc = _desc(row)
            gsum += v
            gcnt += 1
            e = text.get(desc)
            if e is None:
                emb = clap.encode_text([desc])[0].detach().float().cpu()
                text[desc] = {"sum": v.clone(), "cnt": 1, "emb": emb}
            else:
                e["sum"] += v
                e["cnt"] += 1
            tracks += 1
            stream_seconds += pcm.size / float(config.SR)
            if bar is not None:
                bar.update(1)
                bar.set_postfix(s=f"{stream_seconds:.0f}",
                                desc=desc[:24])
            if args.limit and tracks >= args.limit:
                break
            if args.save_every and tracks % args.save_every == 0:
                _save(_pack(gsum, gcnt, text, P), args.fields_out)
    finally:
        if bar is not None:
            bar.close()
    fields = _pack(gsum, gcnt, text, P)
    _save(fields, args.fields_out)
    print(f"build done: {tracks} tracks, {len(text)} descriptions",
          flush=True)
    return 0


def _pack(gsum, gcnt, text, P):
    entries = {}
    for desc, e in text.items():
        n = max(1, int(e["cnt"]))
        entries[desc] = {"v": (e["sum"] / float(n)).contiguous(),
                         "emb": e["emb"].contiguous(),
                         "count": int(e["cnt"])}
    return {"global": (gsum / float(max(1, gcnt))).contiguous(),
            "text": entries, "proto_frames": int(P)}


def _select(text, emb):
    if not text:
        return None, None
    keys = list(text)
    E = torch.stack([text[k]["emb"] for k in keys]).float()
    E = E / (E.norm(dim=1, keepdim=True) + 1e-8)
    q = emb.detach().float().cpu().reshape(-1)
    q = q / (q.norm() + 1e-8)
    i = int(torch.argmax(E @ q))
    return keys[i], text[keys[i]]["v"]


# ---------------------------------------------------------------- flow world
class FlowWorld:
    """The basic Euler flow as a LIT world: two fields, standard steps."""

    def __init__(self, codec, clap, desc, fields, steps, device=None,
                 noise_scale=None):
        self.codec = codec
        self.clap = clap
        self.device = torch.device(device or config.DEVICE)
        self.desc = desc.detach().float().to(self.device).reshape(-1)
        self.fields = [f.detach().float().to(self.device) for f in fields]
        self.T = int(self.fields[0].shape[-1])
        self.steps = int(steps or config.EULER_STEPS)
        self.h = 1.0 / self.steps
        self.noise_scale = float(config.NOISE_SCALE if noise_scale is None
                                 else noise_scale)
        self.noise = None
        self.x = None
        self.t = 0.0
        self.step_i = 0
        self.root_key = None
        self.last_sim = None

    # -- obs / key ----------------------------------------------------
    def _obs(self):
        return {"x": self.x, "t": float(self.t), "step": int(self.step_i),
                "desc": self.desc}

    def _words(self, obs):
        vec = encoding.state_vector(obs["x"], obs["t"], obs["step"],
                                    obs["desc"], [0.0] * 6, False)
        return encoding.state_words(encoding.quantize_vec(vec))

    def key(self, obs):
        return (encoding.state_key(self._words(obs)), 0)

    def state_word(self, obs):
        return encoding.state_word(self._words(obs))

    # -- world --------------------------------------------------------
    def reset(self):
        self.noise = pink_noise((config.LATENT_DIM, self.T), self.device,
                                self.noise_scale)
        return self.replay(self.noise)

    def replay(self, noise):
        self.noise = noise.detach().to(self.device).clone()
        self.x = self.noise.clone()
        self.t = 0.0
        self.step_i = 0
        obs = self._obs()
        self.root_key = self.key(obs)
        return obs

    def _as_action(self, action):
        if hasattr(action, "kind") and hasattr(action, "id"):
            return self.decode(action)
        return action

    def step(self, action):
        proto, _scale, _ = self._as_action(action)
        if self.t >= 1.0:
            return self._obs()
        proto = int(proto) % len(self.fields)
        self.x = self.x + self.h * self.fields[proto]
        self.t = min(1.0, self.t + self.h)
        self.step_i += 1
        return self._obs()

    def actions(self, obs):
        if obs["t"] >= 1.0:
            return []
        return [(p, 1.0, 0) for p in range(len(self.fields))]

    def suggest(self, obs, rng):
        _ = obs, rng
        return (0, 1.0, 0)          # the description field, unit step

    def sample(self, obs, rng):
        _ = obs
        return (rng.randrange(len(self.fields)), 1.0, 0)

    def judge(self, obs):
        if obs["t"] < 1.0 - 1e-6:
            return (0, 0)
        if not torch.isfinite(obs["x"]).all():
            return (0, 1)
        return (1, 0)

    def encode(self, action):
        proto, scale, branch = action
        code = encoding.action_code(float(proto), float(scale), int(branch))
        la = LitAction()
        la.kind = 0
        la.id = code & 0xFFFFFFFF
        la.x = (code >> 32) & 0xFFFFFFFF
        la.y = 0
        la.cost = 1
        return la

    def decode(self, la):
        code = (int(la.id) | (int(la.x) << 32)) & U64
        a0, scale, branch, _ = encoding.action_vec(code)
        return (int(round(a0)), float(scale), int(round(branch)))

    # -- post-halt IF / audio -----------------------------------------
    def if_scores(self, obs):
        if self.codec is None or self.clap is None:
            return None
        T = obs["x"].shape[-1]
        W = min(config.JUDGE_FRAMES, T)
        starts = ([0] if T <= W else
                  [int(round(s)) for s in np.linspace(0, T - W,
                                                       max(1, config.JUDGE_WINDOWS))])
        sims = []
        with torch.no_grad():
            for st in starts:
                seg = obs["x"][:, st:st + W]
                wav = self.codec.decode_latent(seg[None])
                audio = self.clap.encode_audio(wav, sr=self.codec.sr)
                sims.append(float(self.clap.similarity(
                    audio, self.desc[None])[0]))
        self.last_sim = float(sum(sims) / len(sims))
        return self.last_sim

    def final_audio(self, obs):
        with torch.no_grad():
            return self.codec.decode_latent(obs["x"][None])


# ---------------------------------------------------------------- generate
def gen(args):
    d = torch.load(str(args.fields), map_location="cpu", weights_only=False)
    text = d.get("text") or {}
    global_v = d.get("global")
    codec = EncodecCodec(device=args.device)
    clap = ClapEncoder(device=args.device)
    prompt = clap.encode_text([args.text])[0].detach().float().to(args.device)
    T = max(2, int(round(args.seconds * config.FRAME_RATE)))
    matched, v_text = _select(text, prompt)
    if v_text is None:
        print("no text fields; build first", flush=True)
        return 1
    fields = [_resample(v_text, T), _resample(global_v, T)]
    torch.manual_seed(args.seed)
    world = FlowWorld(codec, clap, prompt, fields, steps=args.steps,
                      device=args.device)
    model = LitWorld(world, seed=args.seed)
    bar = _progress(args.max_nodes, "search", "step")
    def _on_step(steps, obs, act, why, stats):
        _ = steps, act, stats
        if bar is not None:
            bar.update(1)
            bar.set_postfix(t=f"{obs['t']:.2f}", why=why)
    try:
        stats = model.learn(max_steps=int(args.max_nodes), stop_on_win=True,
                            save=False, log_every=1e9, on_step=_on_step)
    finally:
        if bar is not None:
            bar.close()
    sess = model.sessions.get(world.root_key)
    path = sess.plan(sess.root_node) if sess is not None else None
    if path is None and sess is not None:
        path = sess.plan(sess.root_node, allow_dead=True)
    if path is None:
        print("no halting path (increase --max-nodes)", flush=True)
        return 1
    obs = world.replay(world.noise)
    rbar = _progress(len(path), "replay", "step")
    for la in path:
        obs = world.step(la)
        if rbar is not None:
            rbar.update(1)
    if rbar is not None:
        rbar.close()
    print("IF + decode ...", flush=True)
    sim = world.if_scores(obs)
    wav = world.final_audio(obs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    sf.write(str(out), wav[0, 0].detach().cpu().numpy(), codec.sr)
    if args.tree_out:
        sess.save(str(args.tree_out))
    print(f"WIN: path {len(path)} steps, t={obs['t']:.3f}, "
          f"clap {sim:.4f}, desc '{matched[:80]}', wav {out}", flush=True)
    print(f"stats: {stats}", flush=True)
    return 0


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="stream FMA and build flow fields")
    b.add_argument("--hf-dataset", default="CLAPv2/MusicCaps")
    b.add_argument("--hf-split", default="train")
    b.add_argument("--hf-endpoint", default="",
                   help="e.g. https://hf-mirror.com")
    b.add_argument("--limit", type=int, default=2000,
                   help="tracks to stream; 0 = all 106k")
    b.add_argument("--max-seconds", type=float, default=config.MAX_SECONDS)
    b.add_argument("--proto-frames", type=int, default=config.PROTO_FRAMES)
    b.add_argument("--fields-out", default=str(FIELDS))
    b.add_argument("--save-every", type=int, default=0,
                   help="tracks between field snapshots; 0 = only at end")
    b.add_argument("--device", default=config.DEVICE)

    g = sub.add_parser("gen", help="prompt -> Euler program -> wav")
    g.add_argument("--fields", default=str(FIELDS))
    g.add_argument("--text", required=True)
    g.add_argument("--seconds", type=float, default=30.0)
    g.add_argument("--steps", type=int, default=config.EULER_STEPS)
    g.add_argument("--max-nodes", type=int, default=config.MAX_NODES)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default=str(config.OUT / "flow.wav"))
    g.add_argument("--tree-out", default=None)
    g.add_argument("--device", default=config.DEVICE)

    args = p.parse_args(argv)
    if args.cmd == "build":
        return build(args)
    return gen(args)


if __name__ == "__main__":
    raise SystemExit(main())
