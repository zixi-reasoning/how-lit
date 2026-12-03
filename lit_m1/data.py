"""Streamed fma-labeled data + EnCodec/CLAP latent cache (full songs).

The HF dataset `Reubencf/fma-labeled` is streamed, never downloaded in
full.  Each row has two condition texts, encoded separately by CLAP2:
`description` and `lyrics` (empty lyrics -> zero embedding).

A cache item is the **full track** (capped at MAX_SECONDS for memory):
    latent [128,T], cond [1024], desc [512], lyrics [512],
    has_lyrics bool, text str
Latents have different T; the cache stores them as a list.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF
from tqdm import tqdm

from . import config
from .codebook import _norm_time
from .noise import pink_noise_np


# ---------------------------------------------------------------- audio
def _to_mono(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # HF Audio arrays are (channels, samples) or (samples, channels).
        if arr.shape[0] <= 8:
            return arr.mean(axis=0)
        return arr.mean(axis=1)
    raise ValueError(f"unsupported audio array shape {arr.shape}")


def clip_from_row(row, max_seconds: float = config.MAX_SECONDS) -> torch.Tensor:
    """row['audio'] -> mono [1,T] at config.SR; the full track, capped."""
    arr, sr0 = _audio_cell(row["audio"])
    arr = _to_mono(arr)
    if max_seconds:
        n = int(round(float(max_seconds) * sr0))
        arr = arr[:n]
    if arr.size == 0:
        raise ValueError("empty audio")
    wav = torch.from_numpy(np.ascontiguousarray(arr))[None]  # [1,T]
    if sr0 != config.SR:
        wav = AF.resample(wav, sr0, config.SR)
    return wav


def _audio_cell(a) -> tuple[np.ndarray, int]:
    """HF audio cell -> (float32 array, sample rate).

    Handles both the decoded form {"array","sampling_rate"} (toy rows)
    and the raw form {"path","bytes"} produced by Audio(decode=False).
    Decoding here (not inside the HF iterator) lets one unreadable file
    be a skipped row instead of a dead stream.
    """
    if a.get("array") is not None:
        sr0 = int(a.get("sampling_rate") or config.SR)
        return np.asarray(a["array"], dtype=np.float32), sr0
    data = a.get("bytes")
    if not data:
        path = a.get("path")
        if path and Path(path).is_file():
            data = Path(path).read_bytes()
    if not data:
        raise ValueError("audio cell has neither array nor bytes")
    return _decode_bytes(data)


def _decode_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes with every decoder we have, widest last.

    soundfile (libsndfile: wav/flac/ogg/mp3) -> PyAV (everything ffmpeg
    demuxes, in process) -> ffmpeg CLI (last resort, resampled to SR).
    A track is skipped only if all three refuse it.
    """
    errors = []
    try:
        import io

        import soundfile as sf

        arr, sr0 = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return np.asarray(arr, dtype=np.float32), int(sr0)
    except Exception as exc:
        errors.append(f"soundfile: {exc}")
    try:
        return _decode_av(data)
    except Exception as exc:
        errors.append(f"av: {exc}")
    try:
        return _decode_ffmpeg(data)
    except Exception as exc:
        errors.append(f"ffmpeg: {exc}")
    raise ValueError("no decoder accepted the audio: " + " | ".join(errors))


def _decode_av(data: bytes) -> tuple[np.ndarray, int]:
    """PyAV decode: any container ffmpeg can demux, downmixed to mono."""
    import io

    import av

    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream")
        sr0 = int(stream.codec_context.sample_rate or 0)
        resampler = av.AudioResampler(format="fltp", layout="mono")
        chunks = []

        def drain(frames):
            nonlocal sr0
            for frame in frames:
                chunks.append(frame.to_ndarray().reshape(-1))
                sr0 = int(frame.sample_rate or sr0)

        for frame in container.decode(stream):
            drain(resampler.resample(frame))
        drain(resampler.resample(None))
    if not chunks:
        raise ValueError("decoded no audio frames")
    return np.concatenate(chunks).astype(np.float32), sr0 or config.SR


def _decode_ffmpeg(data: bytes) -> tuple[np.ndarray, int]:
    """ffmpeg CLI last resort; returns mono f32 at config.SR."""
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found")
    out = subprocess.run(
        [exe, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-vn", "-f", "f32le", "-ac", "1", "-ar", str(config.SR), "pipe:1"],
        input=data, capture_output=True, check=False,
    )
    if out.returncode != 0 or not out.stdout:
        detail = out.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError(detail[-1] if detail else "ffmpeg decode failed")
    return np.frombuffer(out.stdout, dtype="<f4").copy(), config.SR


def texts(row) -> tuple[str, str, bool]:
    desc = row.get("description") or ""
    lyrics = row.get("lyrics") or ""
    has = bool(row.get("has_lyrics")) or bool(str(lyrics).strip())
    return str(desc), str(lyrics), has


# ---------------------------------------------------------------- stream
def stream_items(dataset: str = config.HF_DATASET, limit: int | None = None,
                 split: str = "train", skip: int = 0):
    """Stream rows with audio left undecoded.

    The HF Audio feature decodes eagerly inside the dataset iterator, so
    one unreadable file (LibsndfileError: format not recognised) kills
    the whole run.  decode=False keeps raw bytes; prepare_row decodes and
    skips a bad track.  `skip` resumes a partially built cache by row.
    """
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    if skip:
        ds = ds.skip(int(skip))
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        yield row


def prepare_row(row, codec, clap, max_seconds: float = config.MAX_SECONDS,
                ctc=None) -> dict | None:
    try:
        wav = clip_from_row(row, max_seconds=max_seconds)
        latent = codec.encode_latent(wav)[0].detach().cpu()       # [128,T]
        desc, lyrics, has = texts(row)
        d = clap.encode_text([desc])[0].detach().cpu()            # [512]
        # Lyrics never go through CLAP: the lyric path is the CTC
        # alignment (one character token per 75 Hz frame).
        lyric_ids = None
        if ctc is not None and has:
            try:
                ids = ctc.align(wav, config.SR, lyrics,
                                frames=int(latent.shape[-1]))
                lyric_ids = torch.from_numpy(ids)
            except Exception as exc:
                tqdm.write(f"ctc align failed: {type(exc).__name__}: {exc}")
        return {
            "latent": latent,
            "cond": torch.cat([d, torch.zeros_like(d)]).cpu(),
            "desc": d,
            "lyrics": torch.zeros_like(d),       # CLAP lyrics removed
            "has_lyrics": has,
            "text": desc,
            "lyric_text": lyrics,
            "lyric_ids": lyric_ids,
        }
    except Exception as exc:  # one bad row must not kill the stream
        tqdm.write(f"skip row: {type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------- cache
class LatentCache:
    COUNT = "count.txt"

    @staticmethod
    def meta(cache_dir) -> tuple[int, int]:
        """(tracks, rows) already cached; legacy caches are counted."""
        out = Path(cache_dir)
        p = out / LatentCache.COUNT
        if p.exists():
            parts = p.read_text().split()
            if len(parts) == 2:
                return int(parts[0]), int(parts[1])
        tracks = 0
        for f in sorted(out.glob("shard_*.pt")):
            payload = torch.load(f, map_location="cpu", weights_only=False)
            tracks += len(payload["latent"])
        return tracks, tracks

    @staticmethod
    def _write_count(out, tracks: int, rows: int) -> None:
        (Path(out) / LatentCache.COUNT).write_text(f"{int(tracks)} {int(rows)}\n")

    @staticmethod
    def build(dataset: str, out_dir, codec, clap, limit: int | None = None,
              shard_size: int = 16,
              max_seconds: float = config.MAX_SECONDS, ctc=None,
              skip_rows: int = 0, shard_start: int = 0,
              tracks_before: int = 0) -> Path:
        """Stream `limit` more rows after `skip_rows`; continue shards."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        items, shard, total, rows_seen = [], int(shard_start), 0, 0

        def flush():
            nonlocal items, shard
            if not items:
                return
            payload = {
                # full-song latents have different T -> keep a list
                "latent": [x["latent"] for x in items],
                "cond": torch.stack([x["cond"] for x in items]),
                "desc": torch.stack([x["desc"] for x in items]),
                "lyrics": torch.stack([x["lyrics"] for x in items]),
                "has_lyrics": [bool(x["has_lyrics"]) for x in items],
                "text": [x["text"] for x in items],
                "lyric_text": [x["lyric_text"] for x in items],
                "lyric_ids": [x["lyric_ids"] for x in items],
            }
            torch.save(payload, out / f"shard_{shard:05d}.pt")
            tqdm.write(f"wrote {out / f'shard_{shard:05d}.pt'} ({len(items)} tracks)")
            LatentCache._write_count(out, tracks_before + total,
                                     skip_rows + rows_seen)
            shard += 1
            items = []

        pbar = tqdm(total=limit, desc="fma-labeled", unit="track",
                    dynamic_ncols=True)
        try:
            for i, row in enumerate(stream_items(dataset, limit=limit,
                                                 skip=skip_rows)):
                rows_seen = i + 1
                desc = str(row.get("description") or row.get("id") or "")
                desc = " ".join(desc.split())[:56]
                pbar.set_postfix_str(f"row {skip_rows + i} | {desc}",
                                     refresh=False)
                item = prepare_row(row, codec, clap, max_seconds=max_seconds,
                                   ctc=ctc)
                pbar.update(1)
                if item is None:
                    continue
                items.append(item)
                total += 1
                if len(items) >= shard_size:
                    flush()
        finally:
            pbar.close()
        flush()
        LatentCache._write_count(out, tracks_before + total,
                                 skip_rows + rows_seen)
        tqdm.write(f"cache done: {out} tracks {tracks_before + total} "
                   f"(+{total} this run)")
        return out

    @staticmethod
    def load(cache_dir) -> dict:
        cache_dir = Path(cache_dir)
        files = sorted(cache_dir.glob("shard_*.pt"))
        if not files:
            raise FileNotFoundError(f"no shards in {cache_dir}")
        parts = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
        out = {
            "latent": [x for p in parts for x in p["latent"]],
            "cond": torch.cat([p["cond"] for p in parts]),
            "desc": torch.cat([p["desc"] for p in parts]),
            "lyrics": torch.cat([p["lyrics"] for p in parts]),
            "has_lyrics": [h for p in parts for h in p["has_lyrics"]],
            "text": [t for p in parts for t in p["text"]],
            "lyric_text": [t for p in parts
                           for t in p.get("lyric_text", [""] * len(p["text"]))],
            "lyric_ids": [x for p in parts
                          for x in p.get("lyric_ids", [None] * len(p["text"]))],
        }
        return out


class VelocityCache:
    """Compact cache: v = x1 - pink_noise(x0), time-normalized.

    768 KB per track (128 x 1500 float32) instead of the full latent, so
    25k tracks fit in ~19 GB.  Resume is incremental via vcount.txt; the
    per-row noise is seeded by (seed, row), so a resumed run matches the
    uninterrupted one.
    """

    COUNT = "vcount.txt"

    @staticmethod
    def meta(cache_dir) -> tuple[int, int]:
        p = Path(cache_dir) / VelocityCache.COUNT
        if p.exists():
            parts = p.read_text().split()
            if len(parts) == 2:
                return int(parts[0]), int(parts[1])
        return 0, 0

    @staticmethod
    def _write_count(out, tracks: int, rows: int) -> None:
        (Path(out) / VelocityCache.COUNT).write_text(
            f"{int(tracks)} {int(rows)}\n")

    @staticmethod
    def build(dataset: str, out_dir, codec, clap, limit: int | None = None,
              shard_size: int = 64,
              max_seconds: float = config.MAX_SECONDS, ctc=None,
              proto_frames: int = config.PROTO_FRAMES, seed: int = 0,
              skip_rows: int = 0, shard_start: int = 0,
              tracks_before: int = 0) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        items, shard, total, rows_seen = [], int(shard_start), 0, 0

        def flush():
            nonlocal items, shard
            if not items:
                return
            x_mean = torch.stack([x["x_norm"] for x in items]).mean(dim=0)
            payload = {
                "v": [x["v"] for x in items],          # [128, proto_frames]
                "lyric_ids": [x["lyric_ids"] for x in items],
                "x_mean": x_mean,                      # [128, proto_frames]
                "n": len(items),
            }
            torch.save(payload, out / f"vshard_{shard:05d}.pt")
            tqdm.write(f"wrote {out / f'vshard_{shard:05d}.pt'} ({len(items)} tracks)")
            VelocityCache._write_count(out, tracks_before + total,
                                       skip_rows + rows_seen)
            shard += 1
            items = []

        pbar = tqdm(total=limit, desc="fma-labeled", unit="track",
                    dynamic_ncols=True)
        try:
            for i, row in enumerate(stream_items(dataset, limit=limit,
                                                 skip=skip_rows)):
                rows_seen = i + 1
                desc = str(row.get("description") or row.get("id") or "")
                desc = " ".join(desc.split())[:56]
                pbar.set_postfix_str(f"row {skip_rows + i} | {desc}",
                                     refresh=False)
                item = prepare_row(row, codec, clap, max_seconds=max_seconds,
                                   ctc=ctc)
                pbar.update(1)
                if item is None:
                    continue
                x1 = item["latent"].float()
                rng = np.random.default_rng([int(seed), int(skip_rows + i)])
                x0 = (pink_noise_np(tuple(x1.shape), rng, config.NOISE_SCALE)
                      if config.PINK_NOISE
                      else rng.normal(0.0, config.NOISE_SCALE,
                                      size=tuple(x1.shape)).astype(np.float32))
                v = x1.numpy() - x0
                vn = _norm_time(torch.from_numpy(v), int(proto_frames))
                xn = _norm_time(x1, int(proto_frames))
                items.append({"v": vn, "x_norm": xn,
                              "lyric_ids": item["lyric_ids"]})
                total += 1
                if len(items) >= shard_size:
                    flush()
        finally:
            pbar.close()
        flush()
        VelocityCache._write_count(out, tracks_before + total,
                                   skip_rows + rows_seen)
        tqdm.write(f"velocity cache done: {out} tracks "
                   f"{tracks_before + total} (+{total} this run)")
        return out

    @staticmethod
    def load(cache_dir):
        files = sorted(Path(cache_dir).glob("vshard_*.pt"))
        if not files:
            raise FileNotFoundError(f"no vshards in {cache_dir}")
        vs, toks, x_sum, n = [], [], None, 0
        for f in files:
            p = torch.load(f, map_location="cpu", weights_only=False)
            vs.extend(p["v"])
            toks.extend(p["lyric_ids"])
            xm = p["x_mean"] * int(p["n"])
            x_sum = xm if x_sum is None else x_sum + xm
            n += int(p["n"])
        return torch.stack(vs), x_sum / max(1, n), toks


# ---------------------------------------------------------------- toy
def toy_rows(n: int = 8, sr: int = config.SR, seconds: float = 5.0):
    """Sine/chirp rows for smoke tests; no dataset, no download."""
    out = []
    for i in range(n):
        t = np.arange(int(sr * seconds), dtype=np.float32) / sr
        f0 = 110.0 * (1.0 + 0.5 * (i % 4))
        wav = 0.1 * np.sin(2 * np.pi * f0 * t + 0.2 * np.sin(2 * np.pi * 1.5 * t))
        out.append({
            "audio": {"array": wav, "sampling_rate": sr},
            "description": "a clean sine tone with a slow amplitude wobble",
            "lyrics": "",
            "has_lyrics": False,
        })
    return out


__all__ = [
    "clip_from_row", "texts", "stream_items", "prepare_row",
    "LatentCache", "VelocityCache", "toy_rows",
]
