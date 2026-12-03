"""LIT search over the denoising equation (velocity codebook, no NN).

The tree is the world model of the Euler ODE over the **full song**.  An
action is a velocity prototype + step scale; the transition is
`x += h * step_scale * v_proto(T)`, where the time-normalized prototype
is resampled to the song's length T.  The path to a CLAP goal is a
numerical solution of dx/dt = v.  The initial state is **pink noise**,
not white Gaussian.  No neural network is used.

The codebook *is* the potential: E(x) = ½·mean((x - μ)²) with μ the
codebook's mean latent, so -∇_x E = μ - x is exactly the direction the
prototype search follows.  Prototypes are the discretized descent
directions of that potential; Euler integrates them to t = 1, and
halting is the goal.  There is no similarity threshold anywhere: the
CLAP/CTC scores are a post-halt player IF, never a search gate.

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
from .ctc import LyricCtc, spread, tokenize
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
        lyrics: str,
        has_lyrics: bool,
        codebook: VelocityCodebook,
        steps: int | None = None,
        seconds: float | None = None,
        device=None,
        noise_scale: float | None = None,
        step_grid=(0.75, 1.0, 1.25),
        lyric_ids=None,
        ctc: LyricCtc | None = None,
    ):
        self.codec = codec
        self.clap = clap
        self.device = torch.device(device or config.DEVICE)
        self.steps = int(steps or config.EULER_STEPS)
        self.h = 1.0 / self.steps
        self.gen_seconds = float(config.GEN_SECONDS if seconds is None else seconds)
        self.T = max(2, int(round(self.gen_seconds * config.FRAME_RATE)))
        self.noise_scale = float(config.NOISE_SCALE if noise_scale is None else noise_scale)
        self.step_grid = tuple(float(x) for x in step_grid)

        self.desc = desc.detach().float().to(self.device).reshape(-1)
        self.lyrics = str(lyrics or "")      # lyric text, never a CLAP vector
        self.has_lyrics = bool(has_lyrics)
        self.ctc = ctc

        self.codebook = codebook.to(self.device)
        self.proto_frames = int(self.codebook.meta.get("proto_frames", config.PROTO_FRAMES))
        # Precompute prototype directions once; normalizing on every
        # action call would be wasteful even for a few dozen centers.
        p = self.codebook.protos.reshape(len(self.codebook), -1)
        self._proto_dir = F.normalize(p, dim=1)
        # Potential minimum: the codebook mean latent, resampled to T.
        self._mu_T = self._resample(self.codebook.mean_latent)

        # CTC lyric timeline: the cached training alignment when the
        # world replays a training song, else the text spread over the
        # song with the mean durations learned by the codebook.
        if lyric_ids is None and self.lyrics and self.codebook.token_offsets is not None:
            lyric_ids = spread(tokenize(self.lyrics), self.proto_frames,
                               self.codebook.token_durations)
        self.lyric_ids = (np.asarray(lyric_ids, dtype=np.int16)
                          if lyric_ids is not None else None)
        if self.codebook.token_offsets is not None and self.lyric_ids is not None:
            self._token_v = self.codebook.token_offset_sequence(
                self.lyric_ids, self.proto_frames).to(self.device)
            self._token_v_T = self._resample(self._token_v).to(self.device)
        else:
            self._token_v = None
            self._token_v_T = None

        self.noise = None
        self.x = None
        self.t = 0.0
        self.step_i = 0
        self.root_key = None
        self.last_sim = None
        self.last_ctc = None

    def _lyric_feats(self) -> list[float]:
        """Six CTC progress features at the current Euler time."""
        ids = self.lyric_ids
        if ids is None or ids.size == 0:
            return [0.0] * 6
        f = int(round(min(1.0, max(0.0, self.t)) * (ids.size - 1)))
        cur = int(ids[f])
        nxt = int(ids[min(f + 1, ids.size - 1)])
        prv = int(ids[max(f - 1, 0)])
        lo = f
        while lo > 0 and int(ids[lo - 1]) == cur:
            lo -= 1
        hi = f
        while hi < ids.size - 1 and int(ids[hi + 1]) == cur:
            hi += 1
        run = (f - lo + 1) / max(1, hi - lo + 1)
        pos = f / max(1, ids.size - 1)
        return [max(cur, 0) / 32.0, max(nxt, 0) / 32.0, max(prv, 0) / 32.0,
                pos, run, 0.0 if cur >= 0 else 1.0]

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
            "desc": self.desc,
            "lyric_feats": self._lyric_feats(),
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
        # CTC lyric condition: the velocity at each frame is the global
        # prototype plus the offset of the character being sung there.
        if self._token_v_T is not None:
            v = v + self._token_v_T
        self.x = self.x + (self.h * float(step_scale)) * v
        self.t = min(1.0, self.t + self.h)
        self.step_i += 1
        return self._obs()

    # ------------------------------------------------------------ encoding
    def _words(self, obs):
        vec = encoding.state_vector(
            obs["x"], obs["t"], obs["step"],
            obs["desc"], obs["lyric_feats"], obs["has_lyrics"],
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
            obs["desc"], obs["lyric_feats"], obs["has_lyrics"],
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
    def potential(self, obs) -> float:
        """Codebook potential E(x) = ½·mean((x - μ)²).  Lower is better.

        μ is the codebook mean latent (resampled to the song length);
        -∇_x E = μ - x is the descent direction the prototype policy
        follows.  No threshold: this is a value, not a gate.
        """
        return float(0.5 * ((obs["x"] - self._mu_T) ** 2).mean())

    def _proto_candidates(self, obs, top: int | None = None):
        """Rank every prototype by alignment with -∇E = μ - x.

        No top-k cutoff: `top` only exists for callers that explicitly
        want the single best prototype (argmax), never as a threshold.
        """
        x_norm = F.interpolate(
            obs["x"][None].float(), size=self.proto_frames,
            mode="linear", align_corners=False)[0]
        target = (self.codebook.mean_latent - x_norm).reshape(-1)
        target = target / (target.norm() + 1e-8)
        sims = self._proto_dir @ target
        k = len(self.codebook) if top is None else min(top, len(self.codebook))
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
        """Halting is the goal.  No similarity threshold steers search.

        Reaching t = 1 is the end of the flow: the path there is the
        program.  Whether it *sounds* like the condition is a post-halt
        IF (`if_scores`), reported after the program exists.
        """
        if obs["t"] < 1.0 - 1e-6:
            return (0, 0)
        if not torch.isfinite(obs["x"]).all():
            return (0, 1)
        return (1, 0)

    def if_scores(self, obs):
        """Post-halt player IF: (CLAP desc similarity, CTC lyric similarity).

        These are continuous scores for reporting/comparison only; they
        never gate the search.
        """
        if self.codec is None or self.clap is None:
            return None, None
        T = obs["x"].shape[-1]
        W = min(config.JUDGE_FRAMES, T)
        if T <= W:
            starts = [0]
        else:
            n = max(1, int(config.JUDGE_WINDOWS))
            starts = [int(round(s)) for s in np.linspace(0, T - W, n)]
        sims = []
        ctc_sim = None
        with torch.no_grad():
            for st in starts:
                seg = obs["x"][:, st:st + W]
                wav = self.codec.decode_latent(seg[None])         # [1,1,T]
                audio = self.clap.encode_audio(wav, sr=self.codec.sr)
                sims.append(float(self.clap.similarity(audio, self.desc[None])[0]))
            if self.has_lyrics and self.ctc is not None:
                full = self.codec.decode_latent(obs["x"][None])
                ctc_sim = float(self.ctc.score(full, self.codec.sr, self.lyrics))
        self.last_sim = float(sum(sims) / len(sims))
        self.last_ctc = ctc_sim
        return self.last_sim, ctc_sim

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
    seed: int = 0,
    device=None,
    out_path=None,
    tree_path=None,
    ctc: LyricCtc | None = None,
) -> dict | None:
    """Description + lyrics -> the LIT denoising program -> full-song audio."""
    desc_emb = clap.encode_text([text])
    has_lyrics = bool((lyrics or "").strip())
    world = FlowWorld(
        codec, clap, desc_emb[0], lyrics or "", has_lyrics,
        codebook=codebook, steps=steps, seconds=seconds, device=device,
        ctc=ctc,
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
    # Player IF after halting: scores only, no threshold, no steering.
    world.if_scores(obs)
    final_potential = world.potential(obs)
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
        "potential": final_potential,
        "similarity": world.last_sim,
        "ctc_similarity": world.last_ctc,
        "wav": saved,
        "tree": tree_saved,
        "root_key_hex": encoding.hex16(world.root_key[0]),
        "seconds": world.gen_seconds,
    }


__all__ = ["FlowWorld", "generate"]
