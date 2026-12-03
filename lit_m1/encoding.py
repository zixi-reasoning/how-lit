"""Unified 16-hex encoding, robot-style.

Reuses the robot codec (`sandbox/lerobot_host/lit_codec.py`): state = 64
u64 slots -> one 64-bit key -> 16 hex digits; action = one packed u64 ->
16 hex digits.  The LIT operator only ever sees `lit_key` + `lit_action`;
no raw tensor crosses the ABI.

The 64-dim layout is a named table, not magic offsets:

    block       dims  quant levels
    z_mean        16      8
    z_std         16      8
    z_abs         16      8
    t              1      exact
    step           1      exact
    has_lyrics     1      exact
    desc           6      4
    lyric_ctc      6      4
    pad            1      exact
    total         64

The lyrics are **not** a CLAP embedding: `lyric_ctc` carries the CTC
lyric progress at the current frame (current/next/previous character
token, position, run progress, instrumental flag).  Description stays
CLAP; the lyric timeline comes from `lit_m1/ctc.py`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

from . import config

# The 16-hex convention is vendored into this package (the standalone
# LIT-M1 repo has no robot host); the robot tree keeps the original copy
# in sandbox/lerobot_host/ and imports it from there.
try:
    from .lit_codec import Dim, Schema, hex16, unhex16  # noqa: F401
except ImportError:  # robot-host tree without the vendored file
    _ROBOT_HOST = Path(__file__).resolve().parents[2] / "lerobot_host"
    if str(_ROBOT_HOST) not in sys.path:
        sys.path.insert(0, str(_ROBOT_HOST))
    from lit_codec import Dim, Schema, hex16, unhex16  # noqa: E402,F401

STATE_SLOTS = config.STATE_SLOTS

# (block name, dims, quantization levels; 0 = exact)
LATENT_MEAN_DIMS = 16
LATENT_STD_DIMS = 16
LATENT_ABS_DIMS = 16
DESC_DIMS = 6
LYRICS_DIMS = 6
LAYOUT = (
    ("z_mean", LATENT_MEAN_DIMS, 8),
    ("z_std", LATENT_STD_DIMS, 8),
    ("z_abs", LATENT_ABS_DIMS, 8),
    ("t", 1, 0),
    ("step", 1, 0),
    ("has_lyrics", 1, 0),
    ("desc", DESC_DIMS, 4),
    ("lyric_ctc", LYRICS_DIMS, 4),
    ("pad", 1, 0),
)
TOTAL_STATE_DIMS = sum(n for _name, n, _levels in LAYOUT)
assert TOTAL_STATE_DIMS == STATE_SLOTS


def _state_dims():
    dims = []
    for name, n, _levels in LAYOUT:
        for i in range(n):
            dims.append(Dim(f"{name}{i}", -1e9, 1e9, 8))
    return dims


def _action_dims():
    return [
        # Codebook index.  The wire slot stays 0..255 (8 bits) so any
        # center count <= 256 decodes with the same layout; the machine
        # builds 16 centers by default.
        Dim("a0", 0.0, 255.0, 8),
        Dim("step_scale", 0.5, 1.5, 8),
        Dim("branch", 0.0, 3.0, 2),
        Dim("reserved", 0.0, 0.0, 2),
    ]


SCHEMA = Schema(config.SCHEMA_NAME, _state_dims(), _action_dims())


def _pool(v, n: int) -> list[float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return [0.0] * n
    edges = np.linspace(0, a.size, n + 1).astype(int)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(float(a[lo:hi].mean()) if hi > lo else 0.0)
    return out


def _as_np(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    return x


def state_vector(x, t: float, step: int, desc, lyric_feats,
                 has_lyrics: bool) -> list[float]:
    """Build the 64-dim robot-codec state vector (raw floats).

    `desc` is the CLAP description embedding; `lyric_feats` is the
    6-float CTC lyric progress vector (never a CLAP lyrics embedding).
    """
    z = _as_np(x)
    if z.ndim == 1:
        z = z[:, None]
    mean = z.mean(axis=1)
    std = z.std(axis=1)
    amax = np.abs(z).max(axis=1)
    vec = (_pool(mean, LATENT_MEAN_DIMS)
           + _pool(std, LATENT_STD_DIMS)
           + _pool(amax, LATENT_ABS_DIMS))
    vec += [float(t), float(step) / max(1, config.EULER_STEPS),
            1.0 if has_lyrics else 0.0]
    feats = [float(v) for v in np.asarray(lyric_feats, dtype=np.float64).reshape(-1)[:LYRICS_DIMS]]
    feats += [0.0] * (LYRICS_DIMS - len(feats))
    vec += _pool(_as_np(desc), DESC_DIMS) + feats
    vec += [0.0]
    vec = [0.0 if not math.isfinite(v) else float(v) for v in vec]
    assert len(vec) == TOTAL_STATE_DIMS
    return vec


def quantize_vec(vec):
    """Coarse bins so states repeat and the C triangle guard has a metric.

    Levels come from LAYOUT; exact blocks keep their float.  Repeated
    bins give the same 64-slot words, hence the same 16-hex key.
    """
    out = []
    off = 0
    for _name, n, levels in LAYOUT:
        for v in vec[off:off + n]:
            v = float(v)
            out.append(round(v * levels) / levels if levels else v)
        off += n
    return out


def state_word(vec) -> int:
    """64-dim (quantized) state -> a 64-bit sign fingerprint.

    The C operator's triangle guard compares these words by Hamming
    distance; one bit per state dim is the coarsest metric that keeps the
    layout's full width.
    """
    w = 0
    for i, v in enumerate(vec):
        if float(v) > 0.0:
            w |= 1 << i
    return w & ((1 << 64) - 1)


def state_words(vec) -> tuple[int, ...]:
    return tuple(int(w) for w in SCHEMA.state_words(vec))


def state_key(words) -> int:
    return int(SCHEMA.state_key(words))


def action_code(a0: float, step_scale: float, branch: int = 0) -> int:
    return int(SCHEMA.action_code([float(a0), float(step_scale),
                                   float(branch), 0.0]))


def action_vec(code: int) -> list[float]:
    return list(SCHEMA.action_vec(int(code)))


__all__ = [
    "SCHEMA", "STATE_SLOTS", "LAYOUT", "TOTAL_STATE_DIMS",
    "state_vector", "quantize_vec", "state_word", "state_words",
    "state_key", "action_code", "action_vec", "hex16", "unhex16",
]
