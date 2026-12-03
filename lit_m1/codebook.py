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
    def __init__(self, protos, mean_latent=None, meta=None,
                 token_offsets=None, token_durations=None):
        self.protos = torch.as_tensor(protos, dtype=torch.float32)
        if self.protos.dim() != 3:
            raise ValueError(f"protos must be [K,D,T], got {tuple(self.protos.shape)}")
        if mean_latent is None:
            mean_latent = self.protos.mean(dim=0)
        self.mean_latent = torch.as_tensor(mean_latent, dtype=torch.float32)
        self.meta = dict(meta or {})
        # CTC lyric condition: one velocity offset per character token
        # (blank/space included) and its mean duration share.
        self.token_offsets = (torch.as_tensor(token_offsets, dtype=torch.float32)
                              if token_offsets is not None else None)
        self.token_durations = dict(token_durations or {})

    def __len__(self) -> int:
        return int(self.protos.shape[0])

    def __getitem__(self, i):
        return self.protos[i]

    def to(self, device):
        self.protos = self.protos.to(device)
        self.mean_latent = self.mean_latent.to(device)
        if self.token_offsets is not None:
            self.token_offsets = self.token_offsets.to(device)
        return self

    def token_offset_sequence(self, ids, proto_frames: int) -> torch.Tensor:
        """Token ids [proto_frames] -> velocity offsets [D, proto_frames]."""
        dim = int(self.protos.shape[1])
        if self.token_offsets is None or ids is None:
            return torch.zeros((dim, int(proto_frames)), dtype=torch.float32)
        ids = torch.as_tensor(ids, dtype=torch.long).clamp(-1, self.token_offsets.shape[0] - 1)
        off = self.token_offsets.to("cpu")[ids.clamp(min=0)]      # [T,D]
        off[ids < 0] = 0.0
        return off.t().contiguous()

    @classmethod
    def build(cls, latents, noise_scale: float = config.NOISE_SCALE,
              seed: int = 0, proto_frames: int = config.PROTO_FRAMES,
              residuals: int = RESIDUAL_THREADS,
              token_frames=None) -> "VelocityCodebook":
        """1 main + `residuals` residual centers; no k-means.

        `token_frames` is the per-song CTC lyric alignment (one token id
        per 75 Hz frame, -1 blank) in the same order as `latents`; when
        given, the codebook also learns one velocity offset per lyric
        token (the CTC condition of the flow) and the mean duration of
        each token.
        """
        items = _as_list(latents)
        if not items:
            raise ValueError("no latents to build a codebook from")
        rng = np.random.default_rng(seed)
        vs, means, toks = [], [], []
        dim = int(items[0].shape[0])
        for i, x1 in enumerate(items):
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
            toks.append(token_frames[i] if token_frames is not None
                        and i < len(token_frames) else None)
        if not vs:
            raise ValueError("no usable latents")
        vs = np.stack(vs)
        means = np.stack(means)

        main = vs.mean(axis=0)
        res = vs - main
        picked = _pick_residuals(res, int(residuals))
        centers = np.concatenate([main[None], main[None] + picked], axis=0)
        proto_t = centers.reshape(len(centers), dim, int(proto_frames))
        token_offsets, token_durations = cls._token_table(
            vs, centers, dim, int(proto_frames), toks)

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
            "ctc": int(token_offsets is not None),
        }
        return cls(proto_t, means.mean(axis=0).astype(np.float32), meta,
                   token_offsets=token_offsets,
                   token_durations=token_durations)

    @classmethod
    def build_from_v(cls, vs, mean_latent, token_frames=None,
                     proto_frames: int | None = None,
                     residuals: int = RESIDUAL_THREADS, seed: int = 0):
        """Build the codebook from precomputed time-normalized velocities.

        `vs` is [N, D, proto_frames] or [N, D*proto_frames] (v = x1 - x0
        already); `mean_latent` is the mean of the time-normalized x1.
        This is the compact-cache path: no full latents are kept.
        """
        vs = np.asarray(vs, dtype=np.float32)
        if vs.ndim == 3:
            n, dim, pf = vs.shape
            proto_frames = int(pf)
            vs = vs.reshape(n, dim * pf)
        else:
            dim = int(vs.shape[1] // int(proto_frames))
        proto_frames = int(proto_frames)
        main = vs.mean(axis=0)
        res = vs - main
        picked = _pick_residuals(res, int(residuals))
        centers = np.concatenate([main[None], main[None] + picked], axis=0)
        proto_t = centers.reshape(len(centers), dim, proto_frames)
        toks = list(token_frames) if token_frames is not None else [None] * len(vs)
        token_offsets, token_durations = cls._token_table(
            vs, centers, dim, proto_frames, toks)
        meta = {
            "mode": "residual",
            "protos": int(len(centers)),
            "main_index": 0,
            "residual_threads": int(residuals),
            "latent_dim": dim,
            "proto_frames": proto_frames,
            "samples": int(len(vs)),
            "noise_scale": float(config.NOISE_SCALE),
            "pink_noise": bool(config.PINK_NOISE),
            "seed": seed,
            "ctc": int(token_offsets is not None),
        }
        return cls(proto_t, torch.as_tensor(mean_latent, dtype=torch.float32),
                   meta, token_offsets=token_offsets,
                   token_durations=token_durations)

    @staticmethod
    def _token_table(vs, centers, dim: int, proto_frames: int, token_frames):
        """Per-token velocity offsets from CTC alignments.

        For every song, subtract the best global center and average the
        residual per lyric token.  The result is a table the flow adds
        at each frame: v(f) = center(f) + offset[token(f)].
        """
        if not any(t is not None for t in token_frames):
            return None, {}
        from .ctc import N_CLASSES, durations_from_ids

        offsets = np.zeros((N_CLASSES, dim), dtype=np.float64)
        counts = np.zeros(N_CLASSES, dtype=np.float64)
        grid = np.arange(int(proto_frames))
        for v, ids in zip(vs, token_frames):
            if ids is None:
                continue
            ids = np.asarray(ids)
            if ids.size < 2:
                continue
            idx = np.minimum((grid * ids.size / proto_frames).astype(int),
                             len(ids) - 1)
            ti = ids[idx]
            vf = v / (np.linalg.norm(v) + 1e-8)
            best = int(np.argmax(centers @ vf))
            res = (v - centers[best]).reshape(dim, int(proto_frames))
            for tok in np.unique(ti):
                tok = int(tok)
                if tok < 0:
                    continue
                m = ti == tok
                offsets[tok] += res[:, m].sum(axis=1)
                counts[tok] += float(m.sum())
        seen = counts > 0
        offsets[seen] /= counts[seen, None]
        return offsets.astype(np.float32), durations_from_ids(token_frames)

    def save(self, path) -> Path:
        """Default checkpoint format: safetensors, not JSON."""
        from safetensors.torch import save_file

        path = Path(path)
        if path.suffix != ".safetensors":
            path = path.with_suffix(".safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {str(k): str(v) for k, v in self.meta.items()}
        meta["format"] = "lit_m1.codebook.residual.v2"
        tensors = {
            "protos": self.protos.detach().cpu().contiguous(),
            "mean_latent": self.mean_latent.detach().cpu().contiguous(),
        }
        if self.token_offsets is not None:
            tensors["token_offsets"] = self.token_offsets.detach().cpu().contiguous()
            dur = torch.zeros(int(self.token_offsets.shape[0]), dtype=torch.float32)
            for k, v in self.token_durations.items():
                if 0 <= int(k) < dur.numel():
                    dur[int(k)] = float(v)
            tensors["token_durations"] = dur
        save_file(tensors, str(path), metadata=meta)
        return path

    @classmethod
    def load(cls, path, device=None) -> "VelocityCodebook":
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                protos = f.get_tensor("protos")
                mean = f.get_tensor("mean_latent")
                off = f.get_tensor("token_offsets") if "token_offsets" in keys else None
                dur = f.get_tensor("token_durations") if "token_durations" in keys else None
                meta = dict(f.metadata() or {})
            durations = ({i: float(v) for i, v in enumerate(dur.tolist()) if v > 0}
                         if dur is not None else {})
            cb = cls(protos, mean, meta, token_offsets=off,
                     token_durations=durations)
        else:  # legacy .pt checkpoint
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            cb = cls(ckpt["protos"], ckpt.get("mean_latent"), ckpt.get("meta"),
                     token_offsets=ckpt.get("token_offsets"),
                     token_durations=ckpt.get("token_durations"))
        if device is not None:
            cb.to(device)
        return cb


__all__ = ["VelocityCodebook", "RESIDUAL_THREADS"]
