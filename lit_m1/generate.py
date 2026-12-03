#!/usr/bin/env python3
"""Generate a full song: description + lyrics -> LIT denoising program.

    .venv/bin/python lit_m1/generate.py \
        --ckpt checkpoints/m1_codebook.pt \
        --text "warm lo-fi hip hop" --lyrics "late night, the city hums" \
        --seconds 180 --out outputs/m1.wav

The two texts are handled differently: the description is a CLAP2
embedding; the lyrics are **not** CLAP — they are a CTC character
sequence (aligned to the song by mean durations), so the flow is
conditioned on what is being sung at each frame.  There is no neural
network: the velocity field is the residual codebook plus per-token CTC
offsets, and the LIT tree searches the denoising equation over the full
song length.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lit_m1 import config  # noqa: E402
from lit_m1.clap import ClapEncoder  # noqa: E402
from lit_m1.codebook import VelocityCodebook  # noqa: E402
from lit_m1.codec import EncodecCodec  # noqa: E402
from lit_m1.search import generate  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="residual velocity codebook .pt")
    p.add_argument("--text", required=True, help="description condition")
    p.add_argument("--lyrics", default="", help="separate lyrics condition")
    p.add_argument("--seconds", type=float, default=config.GEN_SECONDS,
                   help="generated song length in seconds")
    p.add_argument("--out", default=str(config.OUT / "m1.wav"))
    p.add_argument("--tree-out", default=None,
                   help="session tree (safetensors); default next to --out")
    p.add_argument("--steps", type=int, default=config.EULER_STEPS)
    p.add_argument("--max-nodes", type=int, default=config.MAX_NODES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=config.DEVICE)
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    codec = EncodecCodec(device=args.device)
    clap = ClapEncoder(device=args.device)
    codebook = VelocityCodebook.load(args.ckpt, device=args.device)
    tree_path = args.tree_out or str(Path(args.out).with_suffix(".safetensors"))

    ctc = None
    if (args.lyrics or "").strip():
        from lit_m1.ctc import LyricCtc
        ctc = LyricCtc(device=args.device)

    result = generate(
        text=args.text,
        lyrics=args.lyrics,
        codec=codec,
        clap=clap,
        codebook=codebook,
        steps=args.steps,
        seconds=args.seconds,
        max_nodes=args.max_nodes,
        seed=args.seed,
        device=args.device,
        out_path=args.out,
        tree_path=tree_path,
        ctc=ctc,
    )
    if result is None:
        print("no halting path found (increase --max-nodes)")
        return 1

    # No JSON artifact: the session tree is safetensors, the audio is wav.
    summary = {
        "text": args.text,
        "lyrics": args.lyrics,
        "seconds": result["seconds"],
        "potential": result["potential"],
        "similarity": result["similarity"],
        "ctc_similarity": result["ctc_similarity"],
        "path_len": result["path_len"],
        "root_key_hex": result["root_key_hex"],
        "stats": {k: v for k, v in result["stats"].items() if k != "elapsed"},
        "wav": result["wav"],
        "tree": result["tree"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
