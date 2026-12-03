"""Residual velocity codebook: 1 main + 15 residual centers, no clustering.

The user's design: a small fixed set of centers on the machine, one main
velocity thread plus residual threads (16 total by default; 32-64 is the
upper useful range, set with --protos).  No k-means (it is slow):

    main      = mean(v)
    residual  = v - main
    centers   = [main, main + r_1, ..., main + r_{K-1}]

The residual centers are taken from the data residuals directly
(norm-sorted, evenly spaced), not clustered.  Songs have different
lengths, so each v is time-normalized to PROTO_FRAMES first; the chosen
center is resampled back to the song's length at sample time.

The LIT tree searches center/step actions, i.e. numerical solutions of
dx/dt = v.  No neural network is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .noise import pink_noise_np

RESIDUAL_THREADS = config.VELOCITY_PROTOS - 1   # 15 by default


def _as_list(latents):
    if torch.is_tensor(latents) and latents.dim() == 3:
        return [latents[i] for i in range(latents.shape[0])]
    return [torch.as_tensor(x, dtype=torch.float32) for x in latents]


def _norm_time(x: torch.Tensor, frames: int) -> torch.Tensor:
    """[D,T] -> [D,frames] by linear interpolation (time-normalized)."""
    if x.shape[-1] == frames:
        return x
    return F.interpolate(x[None].float(), size=frames, mode="linear",
                         align_corners=False)[0]


def _pick_residuals(res: np.ndarray, n: int) -> np.ndarray:
    """Pick n residual vectors directly from the data (no clustering).

    Sort by norm, take n evenly spaced samples.  If the data has fewer
    than n residuals, cycle them so the machine still has exactly
    `n + 1` centers (duplicates are allowed; the action alphabet is
    fixed).
    """
    if len(res) == 0:
        return np.zeros((n, res.shape[1]), dtype=np.float32)
    order = np.argsort(np.linalg.norm(res, axis=1))
    sorted_res = res[order]
    if len(sorted_res) >= n:
        idx = np.round(np.linspace(0, len(sorted_res) - 1, n)).astype(int)
        return sorted_res[idx]
    return sorted_res[np.arange(n) % len(sorted_res)]


class VelocityCodebook:
    def __init__(self, protos, mean_latent=None, meta=None):
        self.protos = torch.as_tensor(protos, dtype=torch.float32)
        if self.protos.dim() != 3:
            raise ValueError(f"protos must be [K,D,T], got {tuple(self.protos.shape)}")
        if mean_latent is None:
            mean_latent = self.protos.mean(dim=0)
        self.mean_latent = torch.as_tensor(mean_latent, dtype=torch.float32)
        self.meta = dict(meta or {})

    def __len__(self) -> int:
        return int(self.protos.shape[0])

    def __getitem__(self, i):
        return self.protos[i]

    def to(self, device):
        self.protos = self.protos.to(device)
        self.mean_latent = self.mean_latent.to(device)
        return self

    @classmethod
    def build(cls, latents, noise_scale: float = config.NOISE_SCALE,
              seed: int = 0, proto_frames: int = config.PROTO_FRAMES,
              residuals: int = RESIDUAL_THREADS) -> "VelocityCodebook":
        """1 main + `residuals` residual centers; no k-means."""
        items = _as_list(latents)
        if not items:
            raise ValueError("no latents to build a codebook from")
        rng = np.random.default_rng(seed)
        vs, means = [], []
        dim = int(items[0].shape[0])
        for x1 in items:
            x1 = x1.detach().float().cpu()
            if x1.shape[-1] < 2:
                continue
            x0 = (pink_noise_np(tuple(x1.shape), rng, noise_scale)
                  if config.PINK_NOISE
                  else rng.normal(0.0, noise_scale, size=tuple(x1.shape)).astype(np.float32))
            v = x1.numpy() - x0
            vn = _norm_time(torch.from_numpy(v), proto_frames).numpy()
            xn = _norm_time(x1, proto_frames).numpy()
            vs.append(vn.reshape(-1))
            means.append(xn)
        if not vs:
            raise ValueError("no usable latents")
        vs = np.stack(vs)
        means = np.stack(means)

        main = vs.mean(axis=0)
        res = vs - main
        picked = _pick_residuals(res, int(residuals))
        centers = np.concatenate([main[None], main[None] + picked], axis=0)
        proto_t = centers.reshape(len(centers), dim, int(proto_frames))

        meta = {
            "mode": "residual",
            "protos": int(len(centers)),
            "main_index": 0,
            "residual_threads": int(residuals),
            "latent_dim": dim,
            "proto_frames": int(proto_frames),
            "samples": int(vs.shape[0]),
            "noise_scale": float(noise_scale),
            "pink_noise": bool(config.PINK_NOISE),
            "seed": seed,
        }
        return cls(proto_t, means.mean(axis=0).astype(np.float32), meta)

    def save(self, path) -> Path:
        """Default checkpoint format: safetensors, not JSON."""
        from safetensors.torch import save_file

        path = Path(path)
        if path.suffix != ".safetensors":
            path = path.with_suffix(".safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {str(k): str(v) for k, v in self.meta.items()}
        meta["format"] = "lit_m1.codebook.residual.v1"
        save_file(
            {
                "protos": self.protos.detach().cpu().contiguous(),
                "mean_latent": self.mean_latent.detach().cpu().contiguous(),
            },
            str(path),
            metadata=meta,
        )
        return path

    @classmethod
    def load(cls, path, device=None) -> "VelocityCodebook":
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                protos = f.get_tensor("protos")
                mean = f.get_tensor("mean_latent")
                meta = dict(f.metadata() or {})
            cb = cls(protos, mean, meta)
        else:  # legacy .pt checkpoint
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            cb = cls(ckpt["protos"], ckpt.get("mean_latent"), ckpt.get("meta"))
        if device is not None:
            cb.to(device)
        return cb


__all__ = ["VelocityCodebook", "RESIDUAL_THREADS"]
