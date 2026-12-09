"""Extract EEG features and ratings from the MUSIN-G public subset.

Input
    raw/eeg/sub-00{1,2,3}/ses-*/..._eeg.set
    raw/eeg/behavioural_data.tsv
    raw/eeg/README

For every subject-session:
    - locate the music interval from the 'stim' and 'opyp' annotations
      (fallback to 7.4-127.4 s);
    - band-pass 1-45 Hz and notch 50 Hz;
    - Welch PSD, 2 s windows;
    - relative theta (4-8), alpha (8-13), beta (13-30), gamma (30-45);
    - alpha asymmetry from left/right channel positions;
    - Shannon entropy of the normalised PSD.

Output
    data/eeg_features.csv
    data/eeg_timeseries.npz  (one example trace and spectrogram for plotting)

Run from the repository root:
    python3 scripts/final/eeg/analyze_eeg.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "eeg"
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

SUBJECTS = ["001", "002", "003"]
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def music_interval(raw):
    starts = [a["onset"] for a in raw.annotations if a["description"] == "stim"]
    ends = [a["onset"] for a in raw.annotations if a["description"] == "opyp"]
    if starts:
        start = float(starts[0])
        later = [e for e in ends if e > start]
        end = float(later[0]) if later else min(raw.times[-1], start + 120)
        if end - start >= 30:
            return start, end
    return 7.4, min(raw.times[-1], 127.4)


def main() -> None:
    behaviour = pd.read_csv(RAW / "behavioural_data.tsv", sep=r"\s+")
    rows = []
    example = None
    for subject in SUBJECTS:
        for session in range(1, 13):
            stem = f"sub-{subject}_ses-{session:02d}_task-MusicListening_run-{session}"
            path = RAW / f"sub-{subject}" / f"ses-{session:02d}" / f"{stem}_eeg.set"
            raw = mne.io.read_raw_eeglab(path, preload=True, verbose=False)
            start, end = music_interval(raw)
            raw.crop(tmin=start, tmax=end)
            raw.filter(1.0, 45.0, verbose=False)
            raw.notch_filter(50.0, verbose=False)
            psd = raw.compute_psd(method="welch", fmin=1, fmax=45, n_fft=500, n_overlap=250, verbose=False)
            power = psd.get_data()  # channels x frequencies
            freqs = psd.freqs
            total = power.sum(axis=1)
            total[total == 0] = 1
            rel = {}
            for name, (lo, hi) in BANDS.items():
                mask = (freqs >= lo) & (freqs < hi)
                rel[name] = float((power[:, mask].sum(axis=1) / total).mean())
            pos = raw.get_montage().get_positions()["ch_pos"]
            left = [i for i, ch in enumerate(raw.ch_names) if pos[ch][0] < -0.01]
            right = [i for i, ch in enumerate(raw.ch_names) if pos[ch][0] > 0.01]
            alpha_mask = (freqs >= 8) & (freqs < 13)
            alpha = power[:, alpha_mask].sum(axis=1)
            asym = float((alpha[right].mean() - alpha[left].mean()) / (alpha.mean() + 1e-12))
            prob = power / total[:, None]
            entropy = float((-(prob * np.log(prob + 1e-12)).sum(axis=1)).mean() / np.log(len(freqs)))

            ratings = behaviour[(behaviour["Subject"] == int(subject)) & (behaviour["Song_ID"] == session)]
            enjoyment = int(ratings["Enjoyment"].iloc[0]) if len(ratings) else np.nan
            familiarity = int(ratings["Familiarity"].iloc[0]) if len(ratings) else np.nan
            rows.append(
                {
                    "subject": subject,
                    "song": session,
                    "theta_rel": rel["theta"],
                    "alpha_rel": rel["alpha"],
                    "beta_rel": rel["beta"],
                    "gamma_rel": rel["gamma"],
                    "alpha_asym": asym,
                    "entropy": entropy,
                    "enjoyment": enjoyment,
                    "familiarity": familiarity,
                    "seconds": float(end - start),
                }
            )
            if subject == "003" and session == 12:
                data = raw.get_data(picks=[0])[0]
                sfreq = raw.info["sfreq"]
                f, t, sxx = spectrogram(data, fs=sfreq, nperseg=int(2 * sfreq), noverlap=int(sfreq), mode="psd")
                keep = (f >= 1) & (f <= 45)
                f, sxx = f[keep], sxx[keep]
                example = (data.copy(), sfreq, f, t, sxx, start, end, subject, session)
            print(subject, session, round(rel["alpha"], 4), enjoyment, familiarity)

    with (DATA / "eeg_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if example is not None:
        data, sfreq, f, t, sxx, start, end, subject, session = example
        np.savez_compressed(
            DATA / "eeg_timeseries.npz",
            data=data,
            sfreq=sfreq,
            freqs=f,
            times=t,
            sxx=sxx,
            start=start,
            end=end,
            subject=subject,
            session=session,
        )
    print("wrote", DATA / "eeg_features.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
