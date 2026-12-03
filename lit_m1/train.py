#!/usr/bin/env python3
"""LIT-M1 — complete training: data -> residual codebook -> LIT tree.

No neural network, no JSON.  Model artifacts are **safetensors**:
  - the residual velocity codebook (1 main + 15 residuals = 16 centers)
  - one C search-tree session per training song (safetensors)

Stages:
  data      stream Reubencf/fma-labeled; cache full-song EnCodec latents
            and the two CLAP conditions (tqdm progress)
  codebook  1 main + (protos-1) residual centers from v = x1 - pink_noise(x0)
  tree      optional Euler rollout (default 0 steps: flow matching trains
            directly on pairs, no integration)

    .venv/bin/python lit_m1/train.py --stage all --limit 300 --rebuild
    .venv/bin/python lit_m1/train.py --toy --limit 2 --stage all

The tree stage uses the C operator's triangle guard and exact-key pop:
every Euler edge is ingested with the 64-bit state word, so the guard and
the pop run in C, not in Python.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tqdm import tqdm  # noqa: E402

from lit_m1 import config, data, encoding  # noqa: E402
from lit_m1.clap import ClapEncoder  # noqa: E402
from lit_m1.codebook import VelocityCodebook  # noqa: E402
from lit_m1.codec import EncodecCodec  # noqa: E402
from lit_m1.ctc import LyricCtc  # noqa: E402
from lit_m1.noise import pink_noise  # noqa: E402
from lit_m1.search import FlowWorld, LitWorld  # noqa: E402


# ---------------------------------------------------------------- data
def _toy_cache(args) -> dict:
    codec = EncodecCodec(device=args.device)
    clap = ClapEncoder(device=args.device)
    rows = data.toy_rows(max(1, args.limit))
    items = [data.prepare_row(r, codec, clap, max_seconds=args.max_seconds)
             for r in rows]
    items = [x for x in items if x is not None]
    return {
        "latent": [x["latent"] for x in items],
        "cond": torch.stack([x["cond"] for x in items]),
        "desc": torch.stack([x["desc"] for x in items]),
        "lyrics": torch.stack([x["lyrics"] for x in items]),
        "has_lyrics": [x["has_lyrics"] for x in items],
        "text": [x["text"] for x in items],
        "lyric_text": [x.get("lyric_text", "") for x in items],
        "lyric_ids": [x.get("lyric_ids") for x in items],
    }


def load_or_build_cache(args) -> dict:
    if args.toy:
        return _toy_cache(args)
    cache = Path(args.cache)
    if args.rebuild and cache.exists():
        shutil.rmtree(cache)
    shards = sorted(cache.glob("shard_*.pt"))
    if shards:
        print("cache:", cache, "shards", len(shards), flush=True)
        return data.LatentCache.load(cache)
    codec = EncodecCodec(device=args.device)
    clap = ClapEncoder(device=args.device)
    ctc = LyricCtc(device=args.device)      # CTC lyric aligner
    data.LatentCache.build(
        args.data, cache, codec, clap,
        limit=args.limit, max_seconds=args.max_seconds, ctc=ctc,
    )
    return data.LatentCache.load(cache)


# ---------------------------------------------------------------- codebook
def build_codebook(cache: dict, args) -> VelocityCodebook:
    cb = VelocityCodebook.build(
        cache["latent"],
        noise_scale=config.NOISE_SCALE,
        seed=args.seed,
        proto_frames=args.proto_frames,
        residuals=args.protos - 1,
        token_frames=cache.get("lyric_ids"),
    )
    path = cb.save(args.codebook_out)
    print("codebook:", path, "centers", len(cb), "meta", cb.meta, flush=True)
    if cb.meta.get("samples", 0) < cb.meta.get("residual_threads", 0):
        print(f"warning: fewer songs than residual threads; residuals are "
              f"cycled. Use --limit >= {args.protos} for {args.protos - 1} "
              f"distinct residuals.", flush=True)
    return cb


# ---------------------------------------------------------------- tree
@torch.no_grad()
def _best_center(cb: VelocityCodebook, v: torch.Tensor,
                 proto_frames: int) -> int:
    vn = F.interpolate(v[None].float(), size=proto_frames, mode="linear",
                       align_corners=False)[0].reshape(-1)
    vn = vn / (vn.norm() + 1e-8)
    p = cb.protos.reshape(len(cb), -1)
    p = p / (p.norm(dim=1, keepdim=True) + 1e-8)
    return int(torch.argmax(p @ vn))


def grow_tree(cache: dict, cb: VelocityCodebook, args) -> Path:
    tree_dir = Path(args.tree_out)
    if args.tree_steps <= 0:
        # Flow matching trains directly on data pairs (v = x1 - x0):
        # 0 Euler steps, so there are no simulated edges to ingest.
        print("tree: 0 Euler steps (flow-matching training); no trees grown",
              flush=True)
        return tree_dir
    tree_dir.mkdir(parents=True, exist_ok=True)
    latents = cache["latent"]
    descs = cache["desc"]
    has = cache["has_lyrics"]
    texts = cache.get("lyric_text") or [""] * len(latents)
    lids = cache.get("lyric_ids") or [None] * len(latents)
    proto_frames = int(cb.meta.get("proto_frames", config.PROTO_FRAMES))
    n = len(latents)
    for i in tqdm(range(n), desc="tree", unit="song"):
        x1 = latents[i].detach().to(args.device)
        T = int(x1.shape[-1])
        world = FlowWorld(
            None, None,
            descs[i], texts[i], bool(has[i]),
            codebook=cb,
            steps=args.tree_steps,
            seconds=T / config.FRAME_RATE,
            device=args.device,
            lyric_ids=lids[i],
        )
        x0 = pink_noise((config.LATENT_DIM, T), args.device, config.NOISE_SCALE)
        obs = world.replay(x0)
        model = LitWorld(world, seed=args.seed + i)
        sess = model.session(world.root_key)
        sess.root_state(world.root_key, world.state_word(obs))

        center = _best_center(cb, x1 - x0, proto_frames)
        action = (center, 1.0, 0)
        parent = sess.root_node
        for _ in range(args.tree_steps):
            obs2 = world.step(action)
            parent = sess.ingest(
                parent, world.encode(action), world.key(obs2),
                0, 0, world.state_word(obs2),
            )

        path = tree_dir / f"{args.prefix}{encoding.hex16(world.root_key[0])}.safetensors"
        sess.save(str(path))
        model.free()
    print("trees:", tree_dir, "sessions", n, flush=True)
    return tree_dir


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("data", "codebook", "tree", "all"),
                   default="all")
    p.add_argument("--data", default=config.HF_DATASET)
    p.add_argument("--cache", default=str(config.DATA / "cache"))
    p.add_argument("--limit", type=int, default=300,
                   help="number of full songs to stream (>= protos for distinct residuals)")
    p.add_argument("--protos", type=int, default=config.VELOCITY_PROTOS,
                   help="codebook centers: 1 main + protos-1 residuals")
    p.add_argument("--max-seconds", type=float, default=config.MAX_SECONDS,
                   help="cap a full song for memory; 0 = no cap")
    p.add_argument("--proto-frames", type=int, default=config.PROTO_FRAMES)
    p.add_argument("--codebook-out",
                   default=str(config.CKPT / "m1_codebook.safetensors"))
    p.add_argument("--tree-out", default=str(config.CKPT / "trees"))
    p.add_argument("--tree-steps", type=int, default=config.TRAIN_STEPS,
                   help="Euler rollout steps for the training tree; "
                        "flow-matching training is direct, so 0 (default)")
    p.add_argument("--prefix", default="m1_")
    p.add_argument("--toy", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=config.DEVICE)
    args = p.parse_args(argv)

    cache = load_or_build_cache(args)
    print("tracks:", len(cache["latent"]), flush=True)
    if args.stage == "data":
        return 0

    if args.stage in ("codebook", "all"):
        cb = build_codebook(cache, args)
    else:
        cb = VelocityCodebook.load(args.codebook_out, device=args.device)

    if args.stage in ("tree", "all"):
        grow_tree(cache, cb, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
