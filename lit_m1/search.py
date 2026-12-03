"""LIT search over the denoising equation (velocity codebook, no NN).

The tree is the world model of the Euler ODE over the **full song**.  An
action is a velocity prototype + step scale; the transition is
`x += h * step_scale * v_proto(T)`, where the time-normalized prototype
is resampled to the song's length T.  The path to a CLAP goal is a
numerical solution of dx/dt = v.  The initial state is **pink noise**,
not white Gaussian.  No neural network is used.

The operator only sees the 16-hex `lit_key` and `lit_action`; the state
is 64 u64 slots and the action is a packed u64 (see encoding.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config, encoding
from .clap import ClapEncoder
from .codebook import VelocityCodebook
from .codec import EncodecCodec
from .noise import pink_noise

if str(config.LIT_OPERATOR) not in sys.path:
    sys.path.insert(0, str(config.LIT_OPERATOR))
from lit_world import LitAction, LitWorld  # noqa: E402

U64 = (1 << 64) - 1


class FlowWorld:
    """One-shot full-song Euler flow as a LIT world; velocity = codebook."""

    def __init__(
        self,
        codec: EncodecCodec,
        clap: ClapEncoder,
        desc: torch.Tensor,
        lyrics: torch.Tensor,
        has_lyrics: bool,
        codebook: VelocityCodebook,
        steps: int | None = None,
        seconds: float | None = None,
        device=None,
        threshold: float | None = None,
        noise_scale: float | None = None,
        step_grid=(0.75, 1.0, 1.25),
    ):
        self.codec = codec
        self.clap = clap
        self.device = torch.device(device or config.DEVICE)
        self.steps = int(steps or config.EULER_STEPS)
        self.h = 1.0 / self.steps
        self.gen_seconds = float(config.GEN_SECONDS if seconds is None else seconds)
        self.T = max(2, int(round(self.gen_seconds * config.FRAME_RATE)))
        self.threshold = float(config.JUDGE_THRESHOLD if threshold is None else threshold)
        self.noise_scale = float(config.NOISE_SCALE if noise_scale is None else noise_scale)
        self.step_grid = tuple(float(x) for x in step_grid)

        self.desc = desc.detach().float().to(self.device).reshape(-1)
        self.lyrics = lyrics.detach().float().to(self.device).reshape(-1)
        self.has_lyrics = bool(has_lyrics)
        self.cond = torch.cat([self.desc, self.lyrics])[None].to(self.device)

        self.codebook = codebook.to(self.device)
        self.proto_frames = int(self.codebook.meta.get("proto_frames", config.PROTO_FRAMES))
        # Precompute prototype directions once; normalizing on every
        # action call would be wasteful even for a few dozen centers.
        p = self.codebook.protos.reshape(len(self.codebook), -1)
        self._proto_dir = F.normalize(p, dim=1)

        self.noise = None
        self.x = None
        self.t = 0.0
        self.step_i = 0
        self.root_key = None
        self.last_sim = None
        self._judge_cache: dict[tuple[int, int], tuple[int, int]] = {}

    # ------------------------------------------------------------ world
    def reset(self):
        if config.PINK_NOISE:
            self.noise = pink_noise(
                (config.LATENT_DIM, self.T), self.device, self.noise_scale)
        else:
            self.noise = torch.randn(
                config.LATENT_DIM, self.T, device=self.device) * self.noise_scale
        return self.replay(self.noise)

    def replay(self, noise):
        self.noise = noise.detach().to(self.device).clone()
        self.x = self.noise.clone()
        self.t = 0.0
        self.step_i = 0
        obs = self._obs()
        self.root_key = self.key(obs)
        return obs

    def _obs(self):
        return {
            "x": self.x,
            "t": float(self.t),
            "step": int(self.step_i),
            "cond": self.cond,
            "desc": self.desc,
            "lyrics": self.lyrics,
            "has_lyrics": self.has_lyrics,
            "noise": self.noise,
        }

    def _as_action(self, action):
        if hasattr(action, "kind") and hasattr(action, "id") and hasattr(action, "x"):
            return self.decode(action)
        return action

    def _resample(self, v: torch.Tensor) -> torch.Tensor:
        if v.shape[-1] == self.T:
            return v
        return F.interpolate(v[None].float(), size=self.T, mode="linear",
                             align_corners=False)[0]

    def step(self, action):
        proto, step_scale, _branch = self._as_action(action)
        if self.t >= 1.0:
            return self._obs()
        proto = int(proto) % len(self.codebook)
        v = self._resample(self.codebook.protos[proto])
        self.x = self.x + (self.h * float(step_scale)) * v
        self.t = min(1.0, self.t + self.h)
        self.step_i += 1
        return self._obs()

    # ------------------------------------------------------------ encoding
    def _words(self, obs):
        vec = encoding.state_vector(
            obs["x"], obs["t"], obs["step"],
            obs["desc"], obs["lyrics"], obs["has_lyrics"],
        )
        # Coarse bins: repeated states -> the exact-key dominance pop and
        # the Hamming triangle guard both have something to work with.
        vec = encoding.quantize_vec(vec)
        return encoding.state_words(vec)

    def key(self, obs):
        return (encoding.state_key(self._words(obs)), 0)

    def state_word(self, obs):
        """64-bit sign fingerprint; the C triangle guard's metric."""
        vec = encoding.state_vector(
            obs["x"], obs["t"], obs["step"],
            obs["desc"], obs["lyrics"], obs["has_lyrics"],
        )
        return encoding.state_word(encoding.quantize_vec(vec))

    def encode(self, action):
        proto, step_scale, branch = action
        code = encoding.action_code(float(proto), float(step_scale), int(branch))
        la = LitAction()
        la.kind = 0
        la.id = code & 0xFFFFFFFF
        la.x = (code >> 32) & 0xFFFFFFFF
        la.y = 0
        la.cost = 1
        return la

    def decode(self, la):
        code = (int(la.id) | (int(la.x) << 32)) & U64
        a0, step_scale, branch, _ = encoding.action_vec(code)
        return (int(round(a0)), float(step_scale), int(round(branch)))

    # ------------------------------------------------------------ policy
    def _proto_candidates(self, obs, top: int = 16):
        x_norm = F.interpolate(
            obs["x"][None].float(), size=self.proto_frames,
            mode="linear", align_corners=False)[0]
        target = (self.codebook.mean_latent - x_norm).reshape(-1)
        target = target / (target.norm() + 1e-8)
        sims = self._proto_dir @ target
        k = min(top, len(self.codebook))
        return torch.topk(sims, k=k).indices.tolist()

    def actions(self, obs):
        if obs["t"] >= 1.0:
            return []
        return [(p, s, 0) for p in self._proto_candidates(obs)
                for s in self.step_grid]

    def sample(self, obs, rng):
        return (rng.randrange(len(self.codebook)),
                rng.choice(self.step_grid), 0)

    def suggest(self, obs, rng):
        cands = self._proto_candidates(obs, top=1)
        return (cands[0] if cands else 0, 1.0, 0)

    # ------------------------------------------------------------ judge
    def judge(self, obs):
        if obs["t"] < 1.0 - 1e-6:
            return (0, 0)
        if not torch.isfinite(obs["x"]).all():
            return (0, 1)
        k = self.key(obs)
        if k in self._judge_cache:
            return self._judge_cache[k]
        T = obs["x"].shape[-1]
        W = min(config.JUDGE_FRAMES, T)
        if T <= W:
            starts = [0]
        else:
            n = max(1, int(config.JUDGE_WINDOWS))
            starts = [int(round(s)) for s in np.linspace(0, T - W, n)]
        sims = []
        with torch.no_grad():
            for st in starts:
                seg = obs["x"][:, st:st + W]
                wav = self.codec.decode_latent(seg[None])         # [1,1,T]
                audio = self.clap.encode_audio(wav, sr=self.codec.sr)
                sim_desc = float(self.clap.similarity(audio, self.desc[None])[0])
                if self.has_lyrics:
                    sim_lyr = float(self.clap.similarity(audio, self.lyrics[None])[0])
                    sims.append(0.5 * (sim_desc + sim_lyr))
                else:
                    sims.append(sim_desc)
        sim = float(sum(sims) / len(sims))
        self.last_sim = sim
        res = (int(sim >= self.threshold), 0)
        self._judge_cache[k] = res
        return res

    def final_audio(self, obs):
        with torch.no_grad():
            return self.codec.decode_latent(obs["x"][None])


# ---------------------------------------------------------------- driver
def generate(
    text: str,
    lyrics: str,
    codec: EncodecCodec,
    clap: ClapEncoder,
    codebook: VelocityCodebook,
    steps: int | None = None,
    seconds: float | None = None,
    max_nodes: int | None = None,
    threshold: float | None = None,
    seed: int = 0,
    device=None,
    out_path=None,
    tree_path=None,
) -> dict | None:
    """Description + lyrics -> the LIT denoising program -> full-song audio."""
    desc_emb, lyr_emb = clap.encode_pair([text], [lyrics or ""])
    has_lyrics = bool((lyrics or "").strip())
    world = FlowWorld(
        codec, clap, desc_emb[0], lyr_emb[0], has_lyrics,
        codebook=codebook, steps=steps, seconds=seconds, device=device,
        threshold=threshold,
    )
    torch.manual_seed(seed)
    model = LitWorld(world, seed=seed)
    stats = model.learn(
        max_steps=int(max_nodes or config.MAX_NODES),
        stop_on_win=True,
        save=False,
        log_every=10.0,
    )
    sess = model.sessions.get(world.root_key)
    path = sess.plan(sess.root_node) if sess is not None else None
    if path is None and sess is not None:
        # The triangle guard may have marked the goal chain dead; the
        # goal is still a real goal, so retry through dead nodes.
        path = sess.plan(sess.root_node, allow_dead=True)
    if path is None:
        return None

    tree_saved = None
    if tree_path is not None:
        sess.save(str(tree_path))       # C tree -> safetensors, no JSON
        tree_saved = str(tree_path)

    obs = world.replay(world.noise)
    path_hex = []
    for la in path:
        code = (int(la.id) | (int(la.x) << 32)) & U64
        path_hex.append({
            "key_hex": encoding.hex16(world.key(obs)[0]),
            "action_hex": encoding.hex16(code),
        })
        obs = world.step(la)
    wav = world.final_audio(obs)

    saved = None
    if out_path:
        import soundfile as sf
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, wav[0, 0].detach().cpu().numpy(), codec.sr)
        saved = str(out)
    return {
        "audio": wav.detach().cpu(),
        "path_len": len(path),
        "path_hex": path_hex,
        "stats": stats,
        "similarity": world.last_sim,
        "wav": saved,
        "tree": tree_saved,
        "root_key_hex": encoding.hex16(world.root_key[0]),
        "seconds": world.gen_seconds,
    }


__all__ = ["FlowWorld", "generate"]
