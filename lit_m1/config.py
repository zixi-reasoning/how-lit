"""LIT-M1 configuration.

One-shot, non-autoregressive flow: pink noise -> full-song EnCodec latent
in one Euler integration.  CLAP2 is the only text encoder; its joint
512-d space is the condition and the judge.  No neural network is used
for the velocity field: it is a velocity codebook.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent           # LIT-M1 repo root
# Product tree: inside the standalone repo (ROOT/lit_operator), or next
# to the sandbox in the robot tree (repo/sandbox/LIT-M1 -> repo/lit_operator).
_CANDIDATES = (ROOT / "lit_operator", ROOT.parent.parent / "lit_operator")
LIT_OPERATOR = next((p for p in _CANDIDATES if p.is_dir()), _CANDIDATES[0])
REPO = LIT_OPERATOR.parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "outputs"
for _p in (DATA, CKPT, OUT):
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

# Full-song diffusion: no 5 s crop.  A track is capped at MAX_SECONDS
# only to bound memory; shorter tracks stay shorter.
MAX_SECONDS = 240.0             # 4 min cap; full track otherwise
GEN_SECONDS = 180.0             # 3 min full song; override with --seconds
PROTO_FRAMES = 1500             # 20 s at 75 Hz; prototypes time-normalized
JUDGE_FRAMES = 2250             # 30 s CLAP window
JUDGE_WINDOWS = 3               # windows averaged over a full song
PINK_NOISE = True               # 1/f noise, not white Gaussian

# CLAP2 joint embedding (mature); only text encoder allowed
CLAP_HUB = "hf-hub:laion/clap2-small-audioxl-s1B"
CLAP_DIM = 512
CLAP_SR = 32000

# Two condition texts: (1) description, (2) lyrics.  Each is encoded by
# CLAP2 separately; the flow sees the concatenation [desc | lyrics].
HF_DATASET = "Reubencf/fma-labeled"
COND_DIM = 2 * CLAP_DIM        # 1024

# Unified 16-hex encoding (robot-style; the codec is vendored in
# lit_m1/lit_codec.py so LIT-M1 is standalone).
SCHEMA_NAME = "lit_m1_music_v2_ctc"
STATE_SLOTS = 64
ACTION_DIM = 4                 # velocity proto index, step scale, branch, reserved

# The denoising equation is the search object (original core).
# No neural network: velocity prototypes from data pairs, LIT search over
# prototype + step-scale actions.  16 centers (1 main + 15 residuals) is
# enough; 32-64 is the upper useful range.  Override with --protos.
VELOCITY_PROTOS = 16
CODEBOOK_BATCH = 512

# CTC lyric path (lyrics never go through CLAP).  The pretrained
# character-CTC model aligns training audio and supplies the lyric
# timeline; its similarity is reported as the post-halt IF, never used
# as a search threshold.
CTC_SR = 16000

# Euler + LIT search (original).  EULER_STEPS is the *inference* Euler
# integration count for the flow ODE.  Flow-matching training is direct
# (v = x1 - x0, 0 Euler steps): only the codebook is trained, no Euler
# rollout.  Keep the two counts separate; lowering this one would
# truncate inference to that many steps.
EULER_STEPS = 32
TRAIN_STEPS = 0
NOISE_SCALE = 1.0
MAX_NODES = 4000
