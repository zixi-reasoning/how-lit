#!/usr/bin/env python3
"""Build the residual velocity codebook (no NN, no clustering).

One main velocity thread + 15 residual threads = 16 centers by default
(--protos 32/64 also fine).  The residuals are taken directly from the
data (norm-sorted, evenly spaced), not k-means.  Full songs are used,
capped at --max-seconds only for memory.

    .venv/bin/python scripts/build_codebook.py --limit 300 --rebuild
    .venv/bin/python scripts/build_codebook.py --toy --limit 32
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lit_m1 import config, data  # noqa: E402
from lit_m1.clap import ClapEncoder  # noqa: E402
from lit_m1.codebook import VelocityCodebook  # noqa: E402
from lit_m1.codec import EncodecCodec  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=config.HF_DATASET)
    p.add_argument("--cache", default=str(config.DATA / "cache"))
    p.add_argument("--limit", type=int, default=300,
                   help="number of full tracks to stream (>= protos for distinct residuals)")
    p.add_argument("--protos", type=int, default=config.VELOCITY_PROTOS,
                   help="codebook centers: 1 main + protos-1 residuals")
    p.add_argument("--max-seconds", type=float, default=config.MAX_SECONDS,
                   help="cap a track for memory; 0 = no cap")
    p.add_argument("--proto-frames", type=int, default=config.PROTO_FRAMES,
                   help="time-normalized prototype length (75 Hz)")
    p.add_argument("--out", default=str(config.CKPT / "m1_codebook.safetensors"))
    p.add_argument("--toy", action="store_true")
    p.add_argument("--rebuild", action="store_true",
                   help="ignore/remove an existing cache and re-stream")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=config.DEVICE)
    args = p.parse_args(argv)

    cache_dir = Path(args.cache)
    if args.rebuild and cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir)
    codec = None
    clap = None

    if args.toy:
        codec = EncodecCodec(device=args.device)
        clap = ClapEncoder(device=args.device)
        items = [data.prepare_row(r, codec, clap, max_seconds=args.max_seconds)
                 for r in data.toy_rows(max(1, args.limit))]
        latents = [x["latent"] for x in items if x is not None]
    else:
        shards = sorted(cache_dir.glob("shard_*.pt"))
        if shards:
            print("cache:", cache_dir, "shards", len(shards), flush=True)
            latents = data.LatentCache.load(cache_dir)["latent"]
        else:
            codec = EncodecCodec(device=args.device)
            clap = ClapEncoder(device=args.device)
            data.LatentCache.build(
                args.data, cache_dir, codec, clap,
                limit=args.limit, max_seconds=args.max_seconds,
            )
            latents = data.LatentCache.load(cache_dir)["latent"]

    cb = VelocityCodebook.build(
        latents,
        noise_scale=config.NOISE_SCALE,
        seed=args.seed,
        proto_frames=args.proto_frames,
        residuals=args.protos - 1,
    )
    path = cb.save(args.out)
    print("codebook:", path, "centers", len(cb), "meta", cb.meta, flush=True)
    if cb.meta.get("samples", 0) < cb.meta.get("residual_threads", 0):
        print(f"warning: fewer tracks than residual threads; residuals are "
              f"cycled. Use --limit >= {args.protos} for {args.protos - 1} "
              f"distinct residuals.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
