"""CLAP2 wrapper: the only text encoder of LIT-M1.

Two condition texts per item are encoded **separately** by CLAP2:

    (1) description -> [B,512]
    (2) lyrics      -> [B,512]   (zeros when there are no lyrics)

The flow sees `cond = cat(desc_emb, lyrics_emb)` -> [B,1024].  They are
never merged into one prompt.  The same joint space judges generated
audio: cosine(audio, desc) and cosine(audio, lyrics), averaged when
lyrics exist, else the description cosine alone.

Text is English (CLAP2), audio is resampled to 32 kHz and patchified by
the model's own preprocess transform (`AudioNaFlexTransformFactory`),
which returns {"patches", "patch_coord", "patch_valid"}.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import config

_HF_PATCHED = False


def _patch_hf_cache_first():
    """Make open_clip read the HF cache first; only miss goes online.

    open_clip calls `hf_hub_download` for config/weights; without this
    every load re-checks the hub even when the files are cached.
    """
    global _HF_PATCHED
    if _HF_PATCHED:
        return
    try:
        import open_clip.pretrained as P
    except Exception:
        return
    orig = getattr(P, "hf_hub_download", None)
    if orig is None:
        return

    def _cached(*args, **kwargs):
        kwargs.setdefault("local_files_only", True)
        try:
            return orig(*args, **kwargs)
        except Exception:
            kwargs["local_files_only"] = False
            return orig(*args, **kwargs)

    P.hf_hub_download = _cached
    _HF_PATCHED = True


class ClapEncoder:
    hub = config.CLAP_HUB
    dim = config.CLAP_DIM

    def __init__(self, device=None):
        import open_clip

        self.device = torch.device(device) if device is not None else torch.device(config.DEVICE)
        _patch_hf_cache_first()
        model, preprocess = open_clip.create_model_from_pretrained(self.hub, device=self.device)
        model.eval()
        model.requires_grad_(False)
        self.model = model
        self.preprocess = preprocess
        self._patchify = preprocess()          # stateless (waveform, sr) -> patch dict
        try:  # cached tokenizer: no hub round-trip when the files exist
            self.tokenizer = open_clip.get_tokenizer(self.hub, local_files_only=True)
        except Exception:
            self.tokenizer = open_clip.get_tokenizer(self.hub)
        self.context_length = getattr(self.tokenizer, "context_length", None)
        self.sample_rate = int(config.CLAP_SR)  # 32000

    # ------------------------------------------------------------ text
    @torch.no_grad()
    def encode_text(self, texts) -> torch.Tensor:
        """list[str] -> normalized CLAP text embeddings [B,512]."""
        if isinstance(texts, str):
            texts = [texts]
        texts = [t if isinstance(t, str) else ("" if t is None else str(t)) for t in texts]
        if not texts:
            return torch.zeros((0, self.dim), device=self.device)
        tokens = self.tokenizer(texts).to(self.device)
        emb = self.model.encode_text(tokens, normalize=True)
        return emb.float()

    @torch.no_grad()
    def encode_pair(self, desc, lyrics) -> tuple[torch.Tensor, torch.Tensor]:
        """(description, lyrics) -> two independent normalized [B,512] embeddings.

        Empty lyrics give a zero embedding (and are reported to callers
        by their own `has_lyrics` flag); the description is always encoded
        as its own text, so the two conditions never mix.
        """
        desc = [desc] if isinstance(desc, str) else list(desc)
        lyrics = [lyrics] if isinstance(lyrics, str) else list(lyrics)
        if len(desc) != len(lyrics):
            raise ValueError(f"desc/lyrics length mismatch: {len(desc)} vs {len(lyrics)}")

        desc_emb = self.encode_text(desc)
        lyrics_emb = torch.zeros_like(desc_emb)
        has_lyrics = [i for i, text in enumerate(lyrics) if text is not None and str(text).strip()]
        if has_lyrics:
            lyrics_emb[has_lyrics] = self.encode_text([lyrics[i] for i in has_lyrics])
        return desc_emb, lyrics_emb

    # ------------------------------------------------------------ audio
    @staticmethod
    def _as_mono_batch(wav) -> torch.Tensor:
        """[T] / [B,T] / [B,C,T] -> mono float32 [B,1,T]."""
        if not torch.is_tensor(wav):
            wav = torch.as_tensor(wav)
        if wav.dim() == 1:
            wav = wav[None]
        if wav.dim() == 2:
            wav = wav[:, None]
        if wav.dim() != 3:
            raise ValueError(f"expected wav [B,1,T] or [B,T], got {tuple(wav.shape)}")
        if wav.shape[1] != 1:
            wav = wav.mean(dim=1, keepdim=True)
        return wav.float()

    @torch.no_grad()
    def encode_audio(self, wav, sr: int = config.SR) -> torch.Tensor:
        """waveform [B,1,T] (or [B,T]) at `sr` -> normalized CLAP [B,512].

        Mono is enforced, the model's preprocess resamples to 32 kHz and
        patches the log-mel, and variable patch counts are padded with
        patch_valid=False inside the batch.
        """
        wav = self._as_mono_batch(wav).to("cpu")
        if wav.shape[0] == 0:
            return torch.zeros((0, self.dim), device=self.device)

        patches = [self._patchify((wav[i], int(sr))) for i in range(wav.shape[0])]
        n = max(p["patches"].shape[0] for p in patches)

        patch = wav.new_zeros((wav.shape[0], n, patches[0]["patches"].shape[1]))
        coord = torch.zeros((wav.shape[0], n, 2), dtype=torch.long)
        valid = torch.zeros((wav.shape[0], n), dtype=torch.bool)
        for i, p in enumerate(patches):
            k = p["patches"].shape[0]
            patch[i, :k] = p["patches"]
            coord[i, :k] = p["patch_coord"]
            valid[i, :k] = p["patch_valid"]

        audio = {
            "patches": patch.to(self.device),
            "patch_coord": coord.to(self.device),
            "patch_valid": valid.to(self.device),
        }
        emb = self.model.encode_audio(audio, normalize=True)
        return emb.float()

    # ------------------------------------------------------------ judge
    @staticmethod
    def similarity(audio_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """Cosine similarity [B] (inputs are normalized defensively)."""
        a = F.normalize(audio_emb.float(), dim=-1)
        t = F.normalize(text_emb.float(), dim=-1)
        return (a * t).sum(dim=-1)
