"""LIT-M1 configuration: basic Euler flow matching + the LIT operator.

The model is the most basic flow matching: pink noise -> EnCodec latent
by a pure Euler ODE.  The velocity field is the conditional mean of
v = x1 - x0 given the text description (CLAP2).  The LIT operator
searches the Euler actions to the t = 1 halt; the path is the program.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent           # LIT-M1 repo root
# This repo is standalone: the LIT operator lives inside it.  The robot
# world is a separate repository and is never reached from here.
LIT_OPERATOR = ROOT / "lit_operator"
REPO = ROOT
CKPT = ROOT / "checkpoints"
OUT = ROOT / "outputs"
for _p in (CKPT, OUT):
    _p.mkdir(parents=True, exist_ok=True)


def _mps():
    try:
        import torch
        return torch.backends.mps.is_available()
    except Exception:
        return False


def _auto_device() -> str:
    """cuda > mps > cpu; every stage runs on whichever is picked."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "mps" if _mps() else "cpu"


DEVICE = _auto_device()

# EnCodec representation (Facebook codec, mature)
SR = 24000
ENCODEC_BANDWIDTH = 6.0         # 8 codebooks at 6 kbps
LATENT_DIM = 128
FRAME_RATE = 75

# Full-track flow: shorter tracks stay shorter; the cap only bounds
# the encode memory.  PROTO_FRAMES is the time-normalized field length.
MAX_SECONDS = 240.0             # 4 min cap
PROTO_FRAMES = 1500             # 20 s at 75 Hz; fields time-normalized
JUDGE_FRAMES = 2250             # 30 s CLAP window (post-halt IF)
JUDGE_WINDOWS = 3               # windows averaged over the output

# CLAP2 joint embedding (mature); text and audio share the space.
CLAP_HUB = "hf-hub:laion/clap2-small-audioxl-s1B"
CLAP_DIM = 512
CLAP_SR = 32000

# Unified 16-hex encoding (robot-style; the codec is vendored in
# lit_m1/lit_codec.py so LIT-M1 is standalone).
SCHEMA_NAME = "lit_m1_flow_v1"
STATE_SLOTS = 64

# Euler + LIT search.  Training is direct regression (v = x1 - x0,
# 0 Euler steps); EULER_STEPS is the inference integration count.
EULER_STEPS = 32
NOISE_SCALE = 1.0
MAX_NODES = 4000
