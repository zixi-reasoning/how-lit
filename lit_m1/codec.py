"""EnCodec 24 kHz wrapper: the representation of LIT-M1.

The flow works on the continuous latent (`encoder(wav) -> [B,128,T]`,
T = 75 * seconds), never on waveform frames.  The discrete codes
(8 codebooks at 6 kbps) are kept for analysis and for round-tripping
through the quantizer, but training and sampling stay continuous.

All operations are inference-only (`torch.no_grad`, eval mode).  The
model runs on `config.DEVICE`; if an MPS call errors, the codec falls
back to CPU for the rest of its life and warns.
"""
from __future__ import annotations

import warnings

import torch

from . import config


class EncodecCodec:
    def __init__(self, bandwidth: float = config.ENCODEC_BANDWIDTH, device=None):
        from encodec import EncodecModel

        self.device = torch.device(device) if device is not None else torch.device(config.DEVICE)
        self.bandwidth = float(bandwidth)

        model = EncodecModel.encodec_model_24khz()
        model.set_target_bandwidth(self.bandwidth)
        model.eval()
        model.requires_grad_(False)
        self.model = model.to(self.device)

        self.sr = int(model.sample_rate)                 # 24000
        self.frame_rate = int(model.frame_rate)          # 75
        self.dim = int(model.quantizer.dimension)        # 128
        # EnCodec measures bandwidth against the frame rate (75 Hz), not
        # the waveform sample rate: 10 bits * 75 / 1000 = 0.75 kbps per
        # codebook, so 6 kbps -> 8 codebooks.
        self.num_codebooks = int(
            model.quantizer.get_num_quantizers_for_bandwidth(self.frame_rate, self.bandwidth)
        )                                                 # 8 at 6 kbps

    # ------------------------------------------------------------ device
    def to(self, device) -> "EncodecCodec":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def _run(self, fn, *tensors):
        """Call fn on self.device; on an MPS failure retry once on CPU."""
        dev = self.device

        def call(d):
            args = tuple(t.to(d) if torch.is_tensor(t) else t for t in tensors)
            return fn(*args)

        try:
            return call(dev)
        except (RuntimeError, NotImplementedError) as exc:
            if dev.type == "cpu":
                raise
            warnings.warn(
                f"EnCodec call on {dev.type} failed ({exc}); falling back to CPU",
                RuntimeWarning,
                stacklevel=2,
            )
            self.to("cpu")
            return call(self.device)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _as_wav(wav) -> torch.Tensor:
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

    @staticmethod
    def _as_codes(codes) -> torch.Tensor:
        if not torch.is_tensor(codes):
            codes = torch.as_tensor(codes)
        if codes.dim() == 2:
            codes = codes[None]
        if codes.dim() != 3:
            raise ValueError(f"expected codes [B,Q,T], got {tuple(codes.shape)}")
        return codes.long()

    # ------------------------------------------------------------ latent
    @torch.no_grad()
    def encode_latent(self, wav) -> torch.Tensor:
        """wav [B,1,T] or [B,T] -> continuous latent [B,128,T/320]."""
        wav = self._as_wav(wav)
        return self._run(self.model.encoder, wav)

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """continuous latent [B,128,T] -> waveform [B,1,320*T]."""
        if latent.dim() == 2:
            latent = latent[None]
        if latent.dim() != 3:
            raise ValueError(f"expected latent [B,128,T], got {tuple(latent.shape)}")
        return self._run(self.model.decoder, latent.float())

    # ------------------------------------------------------------ codes
    @torch.no_grad()
    def encode_codes(self, wav) -> torch.Tensor:
        """wav -> EnCodec codes [B,Q,T], int64, Q=8 at 6 kbps."""
        latent = self.encode_latent(wav)
        return self.latent_to_codes(latent)

    @torch.no_grad()
    def decode_codes(self, codes) -> torch.Tensor:
        """codes [B,Q,T] -> waveform [B,1,320*T]."""
        codes = self._as_codes(codes)
        return self._run(
            lambda c: self.model.decoder(self.model.quantizer.decode(c.transpose(0, 1).contiguous())),
            codes,
        )

    @torch.no_grad()
    def codes_to_latent(self, codes) -> torch.Tensor:
        """codes [B,Q,T] -> quantized continuous latent [B,128,T]."""
        codes = self._as_codes(codes)
        return self._run(
            lambda c: self.model.quantizer.decode(c.transpose(0, 1).contiguous()),
            codes,
        )

    @torch.no_grad()
    def latent_to_codes(self, latent: torch.Tensor) -> torch.Tensor:
        """continuous latent [B,128,T] -> codes [B,Q,T]."""
        if latent.dim() == 2:
            latent = latent[None]
        if latent.dim() != 3:
            raise ValueError(f"expected latent [B,128,T], got {tuple(latent.shape)}")
        return self._run(
            lambda z: self.model.quantizer.encode(
                z, self.frame_rate, self.bandwidth
            ).transpose(0, 1).contiguous(),
            latent.float(),
        )
