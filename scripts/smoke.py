#!/usr/bin/env python3
"""End-to-end smoke, no dataset download, no neural network.

1. EnCodec sine round-trip.
2. CLAP2 two-condition embeddings + audio embedding.
3. Residual codebook from toy sine latents (1 main + 15 residuals).
4. 16-hex encoding + FlowWorld + LitWorld.learn + plan + decode.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lit_m1 import config, data, encoding  # noqa: E402
from lit_m1.clap import ClapEncoder  # noqa: E402
from lit_m1.codebook import VelocityCodebook  # noqa: E402
from lit_m1.codec import EncodecCodec  # noqa: E402
from lit_m1.search import LitAction, LitWorld, generate  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def check(name: str, fn):
    try:
        out = fn()
        print(f"PASS {name}: {out}")
        return out
    except Exception as exc:
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        raise


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)

    codec = check("encodec load", lambda: EncodecCodec(device=DEV))
    clap = check("clap load", lambda: ClapEncoder(device=DEV))

    sr = codec.sr
    t = np.arange(sr * 3, dtype=np.float32) / sr
    wav = torch.from_numpy(0.1 * np.sin(2 * np.pi * 220 * t))[None]
    latent = check("encodec latent", lambda: codec.encode_latent(wav))
    rec = check("encodec decode", lambda: codec.decode_latent(latent))
    assert latent.shape[1] == config.LATENT_DIM and rec.shape[-1] > 0

    desc_emb, lyr_emb = check(
        "clap pair",
        lambda: clap.encode_pair(["a clean sine tone"], [""]),
    )
    audio_emb = check("clap audio", lambda: clap.encode_audio(rec, sr=sr))
    sim = float(clap.similarity(audio_emb, desc_emb)[0])
    assert desc_emb.shape == (1, 512) and audio_emb.shape == (1, 512)

    rows = data.toy_rows(8)
    items = [data.prepare_row(r, codec, clap) for r in rows]
    items = [x for x in items if x is not None]
    latents = [x["latent"] for x in items]
    cb = check("codebook build", lambda: VelocityCodebook.build(latents, seed=0))
    assert len(cb) == config.VELOCITY_PROTOS

    def hex_probe():
        vec = encoding.state_vector(
            latents[0], 0.0, 0, desc_emb[0], [0.0] * 6, False)
        words = encoding.state_words(vec)
        key = encoding.state_key(words)
        code = encoding.action_code(1, 1.0, 0)
        assert len(encoding.hex16(key)) == 16
        assert len(encoding.hex16(code)) == 16
        return f"key={encoding.hex16(key)} action={encoding.hex16(code)}"

    check("16-hex encoding", hex_probe)

    def c_guard_pop_probe():
        class Stub:
            def key(self, obs):
                return obs[0]

            def state_word(self, obs):
                return obs[1]

        model = LitWorld(Stub(), seed=0)
        sess = model.session((0, 0))
        sess.root_state((0, 0), 0)

        def act(k):
            a = LitAction()
            a.kind = k
            return a

        a = sess.ingest(0, act(1), (5, 0), 0, 0, 0)
        b = sess.ingest(a, act(2), (6, 0), 0, 0, 0)
        c = sess.ingest(b, act(3), (1, 0), 0, 0, 0)
        d = sess.ingest(0, act(4), (1, 0), 0, 0, 0)
        assert sess.node(c).dead == 1          # worse duplicate popped
        assert sess.node(d).dead == 0          # better path wins
        assert sess.key_node[(1, 0)] == d
        x = sess.ingest(0, act(5), (7, 0), 0, 0, (1 << 64) - 1)
        y = sess.ingest(x, act(6), (8, 0), 0, 0, 0)
        assert sess.node(y).dead == 1          # out-and-back detour
        return (f"popped={sess.node(c).dead} best={sess.key_node[(1, 0)]} "
                f"detour={sess.node(y).dead} pruned={sess.pruned}")

    check("C triangle guard + pop", c_guard_pop_probe)

    result = check(
        "lit search + decode",
        lambda: generate(
            "a clean sine tone", "", codec, clap, codebook=cb,
            steps=4, seconds=5, max_nodes=80,
            seed=0, device=DEV, out_path=config.OUT / "smoke.wav",
        ),
    )
    assert result is not None and result["path_len"] > 0
    print("smoke wav:", result["wav"], "sim", result["similarity"],
          "path", result["path_len"], "hex", result["root_key_hex"])
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
