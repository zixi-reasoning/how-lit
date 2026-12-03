"""CTC lyric path: lyrics never go through CLAP.

A pretrained character-CTC acoustic model (wav2vec2-base-960h, 16 kHz,
~50 Hz) supplies the lyric timeline:

  - training: forced alignment of the known lyric characters to the
    track's audio -> one token id per EnCodec 75 Hz frame (blank = -1);
  - inference: the lyric text is spread over the song with the mean
    per-token durations learned from the training alignments (uniform
    if the codebook has none);
  - judge: greedy CTC decode of the generated audio, then character
    edit similarity against the lyric text.

The codebook learns a per-token velocity offset from the same
alignments, so the flow is conditioned on *which* character is being
sung at each frame, not on a pooled CLAP text vector.

No neural network is trained here: the CTC model is a mature pretrained
aligner/recognizer; the lyric condition is a table built from data.
"""
from __future__ import annotations

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF

from . import config

# wav2vec2-base-960h character dictionary: 0 = blank, 1 = word sep.
LABELS = ("-", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L",
          "U", "M", "W", "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X",
          "J", "Q", "Z")
BLANK = 0
N_CLASSES = len(LABELS)
CHAR_TO_ID = {c: i for i, c in enumerate(LABELS)}
WORD_SEP = CHAR_TO_ID["|"]


def tokenize(text) -> list[int]:
    """Lyric text -> CTC token ids (uppercase; unknown chars dropped).

    Index 0 is the CTC blank and is never a target; characters that map
    to it (e.g. a literal hyphen, which the 960h dict uses as blank) are
    dropped, as are characters outside the alphabet.
    """
    ids = []
    for ch in str(text or "").upper():
        if ch.isspace():
            ids.append(WORD_SEP)
        else:
            idx = CHAR_TO_ID.get(ch)
            if idx:  # 0 is blank, not a symbol
                ids.append(idx)
    return ids


def detokenize(ids) -> str:
    return "".join(LABELS[int(i)] for i in ids)


def spread(tokens, frames: int, durations=None) -> np.ndarray:
    """Token ids -> one id per frame (blank = -1), by mean durations.

    `durations` maps token id -> mean frames per occurrence (at the
    target grid).  Each occurrence of a token gets its own weight; the
    weights are normalized to `frames`.  This is the inference-side
    alignment hypothesis when no audio exists yet.
    """
    out = np.full(int(frames), -1, dtype=np.int16)
    if not tokens or frames <= 0:
        return out
    weights = np.array(
        [float(durations.get(int(t), 1.0)) if durations else 1.0
         for t in tokens], dtype=np.float64)
    weights = np.maximum(weights, 1e-3)
    edges = np.round(np.cumsum(weights) / weights.sum() * frames).astype(int)
    edges = np.clip(edges, 0, frames)
    lo = 0
    for tok, hi in zip(tokens, edges):
        if hi > lo:
            out[lo:hi] = int(tok)
        lo = max(lo, hi)
    return out


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (characters)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_similarity(hyp: str, ref: str) -> float:
    """1 - normalized character edit distance."""
    if not ref:
        return 1.0 if not hyp else 0.0
    return 1.0 - edit_distance(hyp, ref) / len(ref)


class LyricCtc:
    """Pretrained character CTC: align training audio, judge generation.

    Weights come from the HF checkpoint `facebook/wav2vec2-base-960h`
    (the same model family as torchaudio's bundle, but the HF line
    downloads fast through the mirror).  The HF head has 32 classes
    (`<pad>,<s>,</s>,<unk>,|,A..Z,'`); we keep only the 29-symbol CTC
    alphabet used by this project: blank + `|` + letters + apostrophe.
    """

    sr = 16000

    def __init__(self, device=None):
        from transformers import Wav2Vec2ForCTC

        self.device = torch.device(device or config.DEVICE)
        try:  # cache first: never re-download when the weights exist
            self.model = Wav2Vec2ForCTC.from_pretrained(
                "facebook/wav2vec2-base-960h", local_files_only=True)
        except Exception:
            self.model = Wav2Vec2ForCTC.from_pretrained(
                "facebook/wav2vec2-base-960h")
        self.model = self.model.to(self.device).eval()
        # HF vocab -> this project's LABELS order (blank + 28 symbols).
        self._keep = torch.tensor([0] + list(range(4, 32)))

    # ------------------------------------------------------------ align
    def _viterbi(self, log_probs: torch.Tensor, targets) -> torch.Tensor:
        """CTC forced alignment in log space on the model's device.

        One vectorized DP step per frame over the blank-extended target
        sequence (length 2L+1).  Runs on CUDA when the model does, and on
        CPU otherwise; there is no C++/CPU-only aligner in the path.
        Returns one token id per 50 Hz frame (0 = blank).
        """
        lp = log_probs[0]                       # [T, C]
        T = int(lp.shape[0])
        L = len(targets)
        if L == 0 or T == 0:
            return torch.zeros(T, dtype=torch.long, device=lp.device)
        if T < L:
            raise ValueError(f"alignment needs >= {L} frames, got {T}")
        ext = torch.zeros(2 * L + 1, dtype=torch.long, device=lp.device)
        ext[1::2] = torch.as_tensor(list(targets), dtype=torch.long,
                                    device=lp.device)
        S = ext.numel()
        neg = torch.finfo(lp.dtype).min
        alpha = torch.full((S,), neg, device=lp.device)
        alpha[0] = lp[0, 0]
        alpha[1] = lp[0, ext[1]]
        # a skip transition j-2 -> j is legal only at a non-blank that
        # differs from the previous non-blank
        skip_ok = torch.zeros(S, dtype=torch.bool, device=lp.device)
        skip_ok[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
        back = torch.zeros((T, S), dtype=torch.int8, device=lp.device)
        pad1 = torch.full((1,), neg, device=lp.device)
        pad2 = torch.full((2,), neg, device=lp.device)
        for t in range(1, T):
            stay = alpha
            adv1 = torch.cat([pad1, alpha[:-1]])
            adv2 = torch.cat([pad2, alpha[:-2]])
            adv2 = torch.where(skip_ok, adv2, neg)
            stacked = torch.stack([stay, adv1, adv2])       # [3, S]
            back[t] = stacked.argmax(dim=0).to(torch.int8)
            alpha = torch.logsumexp(stacked, dim=0) + lp[t, ext]
        j = S - 2 if (S >= 2 and alpha[S - 2] > alpha[S - 1]) else S - 1
        path = torch.empty(T, dtype=torch.long, device=lp.device)
        back_cpu = back.cpu()
        jj = int(j)
        for t in range(T - 1, -1, -1):
            path[t] = ext[jj]
            if t:
                jj -= int(back_cpu[t, jj].item())
        return path

    # ------------------------------------------------------------ core
    @torch.no_grad()
    def log_probs(self, wav, sr: int = config.SR) -> torch.Tensor:
        """waveform -> log-probs [1, T50, 29] at 16 kHz."""
        wav = torch.as_tensor(wav).detach().float().cpu()
        if wav.dim() == 3:
            wav = wav[0, 0]
        elif wav.dim() == 2:
            wav = wav[0]
        if int(sr) != self.sr:
            wav = AF.resample(wav, int(sr), self.sr)
        # HF Wav2Vec2 expects the processor's zero-mean/unit-var input.
        wav = (wav - wav.mean()) / torch.sqrt(wav.var() + 1e-7)
        logits = self.model(wav[None].to(self.device)).logits
        logits = logits[:, :, self._keep.to(logits.device)]
        return torch.log_softmax(logits.float(), dim=-1)

    def align(self, wav, sr: int, lyrics: str, frames: int) -> np.ndarray:
        """Forced-align lyrics -> one token id per target frame (-1 blank).

        `frames` is the EnCodec frame grid (75 Hz).  The 50 Hz CTC path
        is mapped proportionally onto that grid.
        """
        targets = tokenize(lyrics)
        if not targets or frames <= 0:
            return np.full(int(frames), -1, dtype=np.int16)
        lp = self.log_probs(wav, sr)
        aln = self._viterbi(lp, targets).cpu().numpy()
        idx = np.minimum(
            (np.arange(int(frames)) * len(aln) / int(frames)).astype(int),
            len(aln) - 1)
        a = aln[idx]
        out = np.full(int(frames), -1, dtype=np.int16)
        m = a > 0
        out[m] = a[m].astype(np.int16)          # values are token ids
        return out

    def recognize(self, wav, sr: int = config.SR) -> str:
        """Greedy CTC decode -> text (word separators as spaces)."""
        ids = self.log_probs(wav, sr).argmax(-1)[0].tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != BLANK:
                out.append(" " if i == WORD_SEP else LABELS[i])
            prev = i
        return "".join(out).strip()

    def score(self, wav, sr: int, lyrics: str) -> float:
        """Character similarity between the CTC decode and the lyrics."""
        ref = "".join(" " if t == WORD_SEP else LABELS[t]
                      for t in tokenize(lyrics))
        hyp = self.recognize(wav, sr)
        return text_similarity(hyp, ref)


def durations_from_ids(id_seqs) -> dict[int, float]:
    """Mean per-occurrence duration share from 75 Hz alignments.

    `id_seqs` is a list of per-song int arrays (token id or -1).  Runs of
    the same token count as occurrences; the returned value is the mean
    run length as a fraction of that song's frames, so it transfers to
    any target frame grid.
    """
    total, runs = {}, {}
    for ids in id_seqs:
        if ids is None:
            continue
        a = np.asarray(ids)
        if a.size == 0:
            continue
        T = float(len(a))
        prev, n = -1, 0
        for v in a.tolist():
            v = int(v)
            if v == prev:
                n += 1
                continue
            if prev >= 0:
                total[prev] = total.get(prev, 0.0) + n / T
                runs[prev] = runs.get(prev, 0) + 1
            prev, n = v, 1
        if prev >= 0:
            total[prev] = total.get(prev, 0.0) + n / T
            runs[prev] = runs.get(prev, 0) + 1
    return {k: total[k] / max(1, runs[k]) for k in total}


__all__ = [
    "BLANK", "N_CLASSES", "CHAR_TO_ID", "WORD_SEP", "LABELS",
    "tokenize", "detokenize", "spread", "edit_distance", "text_similarity",
    "LyricCtc", "durations_from_ids",
]
