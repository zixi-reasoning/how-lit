"""Pink noise (1/f power) for the flow, not white Gaussian.

The user's default is pink noise.  A 1/sqrt(f) amplitude shaping of white
noise gives a 1/f power spectrum; the result is zero-mean and normalized
to unit standard deviation per row, then scaled by `scale`.

Two implementations share the same recipe: torch for the search, numpy
for the codebook builder.
"""
from __future__ import annotations

import numpy as np
import torch


def _amp_torch(t: int, device):
    f = torch.fft.rfftfreq(t, device=device)
    amp = torch.zeros_like(f)
    amp[1:] = 1.0 / torch.sqrt(f[1:])
    return amp


def _amp_np(t: int):
    f = np.fft.rfftfreq(t).astype(np.float32)
    amp = np.zeros_like(f)
    amp[1:] = 1.0 / np.sqrt(f[1:])
    return amp


def pink_noise(shape, device=None, scale: float = 1.0) -> torch.Tensor:
    """shape [C, T] -> pink noise of the same shape, unit std per row."""
    c, t = int(shape[0]), int(shape[1])
    if t < 2:
        return torch.zeros((c, t), device=device)
    white = torch.randn((c, t), device=device)
    amp = _amp_torch(t, device)
    spec = torch.fft.rfft(white, dim=-1) * amp
    pink = torch.fft.irfft(spec, n=t, dim=-1)
    pink = pink / (pink.std(dim=-1, keepdim=True) + 1e-8)
    return pink * float(scale)


def pink_noise_np(shape, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """shape [C, T] -> numpy pink noise, unit std per row."""
    c, t = int(shape[0]), int(shape[1])
    if t < 2:
        return np.zeros((c, t), dtype=np.float32)
    white = rng.normal(size=(c, t)).astype(np.float32)
    amp = _amp_np(t)
    spec = np.fft.rfft(white, axis=-1) * amp
    pink = np.fft.irfft(spec, n=t, axis=-1).astype(np.float32)
    pink = pink / (pink.std(axis=-1, keepdims=True) + 1e-8)
    return (pink * float(scale)).astype(np.float32)


__all__ = ["pink_noise", "pink_noise_np"]
