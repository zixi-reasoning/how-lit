"""Figures for docs/final/eeg.

Outputs:
    docs/public/final-eeg-waveform.png
    docs/public/final-eeg-features.png
    docs/public/final-eeg-decisions.png

The waveform and spectrogram are observed EEG from one MUSIN-G session.
The decision markers are model output for a virtual listener with that
session's rating and beta power; the caption says so.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GOLD, GRAY, LIGHT, NAVY, RED, save, style

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
PUBLIC = Path(__file__).resolve().parents[3] / "docs" / "public"

# 1. Waveform and time-frequency
z = np.load(DATA / "eeg_timeseries.npz", allow_pickle=True)
data = z["data"] * 1e6
sfreq = float(z["sfreq"])
freqs = z["freqs"]
times = z["times"]
sxx = z["sxx"]
subject = str(z["subject"])
session = str(z["session"])

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
t = np.arange(len(data)) / sfreq
ax.plot(t[: int(20 * sfreq)], data[: int(20 * sfreq)], color=NAVY, lw=0.7)
ax.set_xlim(0, 20)
style(ax, "A. Raw EEG, first 20 s", "microvolt", "seconds")

ax2 = axes[1]
mesh = ax2.pcolormesh(times, freqs, 10 * np.log10(sxx + 1e-12), shading="auto", cmap="magma")
for x in [20, 40, 60, 80, 100]:
    ax2.axvline(x, color="white", lw=0.8, ls=":")
ax2.axhline(8, color="#7fe3ff", lw=0.7, ls="--")
ax2.axhline(13, color="#7fe3ff", lw=0.7, ls="--")
ax2.text(2, 10.5, "alpha 8-13 Hz", color="#7fe3ff", fontsize=7)
ax2.text(2, 20, "beta 13-30 Hz", color="#ffd07f", fontsize=7)
style(ax2, "B. Time-frequency, one song", "frequency (Hz)", "seconds")
fig.colorbar(mesh, ax=ax2, label="power (dB)")

individual = list(csv.DictReader((DATA / "eeg_individual.csv").open(encoding="utf-8")))
action_names = {"0": "continue", "1": "skip", "2": "change"}
for row in individual:
    w = int(row["window"])
    x = 20 + 20 * w
    if x <= times[-1]:
        ax2.text(x - 2, 42, action_names[row["action"]], color="white", fontsize=6.5, rotation=90, va="top")

fig.suptitle(f"EEG during one music session (sub-{subject}, session {session})", x=0.02, ha="left", fontsize=12.2, color="#222222")
fig.text(0.02, -0.04, "Observed EEG from MUSIN-G; decision labels are model output for a virtual listener with this session's rating and beta, not observed button presses.", fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-eeg-waveform.png")

# 2. Features and emotion
features = pd.read_csv(DATA / "eeg_features.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
rng = np.arange(len(features))
for ax, col, title in [
    (axes[0], "beta_rel", "A. Beta power and enjoyment"),
    (axes[1], "alpha_rel", "B. Alpha power and enjoyment"),
]:
    jitter = ((rng * 7) % 10 - 5) * 0.035
    ax.scatter(features["enjoyment"] + jitter, features[col], color=NAVY, s=24, alpha=0.8)
    coef = np.polyfit(features["enjoyment"], features[col], 1)
    xs = np.linspace(1, 4, 40)
    ax.plot(xs, np.polyval(coef, xs), color=RED, lw=1.4, ls="--")
    corr = features["enjoyment"].corr(features[col])
    ax.text(1.05, ax.get_ylim()[1] * 0.92, f"r = {corr:.2f}", fontsize=8, color=RED)
    style(ax, title, "relative band power", "enjoyment (1 = most)")
    ax.set_xlim(0.7, 4.3)
fig.suptitle("EEG features and reported enjoyment (36 sessions)", x=0.02, ha="left", fontsize=12.2, color="#222222")
fig.text(0.02, -0.04, "Observed MUSIN-G features and ratings, three participants, 12 songs each. Correlation is descriptive, not causal.", fontsize=7.0, color=GRAY)
fig.tight_layout(rect=(0, 0.02, 1, 0.9))
save(fig, "final-eeg-features.png")

# 3. Decisions: baseline and counterfactuals
decisions = pd.read_csv(DATA / "eeg_decisions.csv")
ticks = decisions["tick"].to_numpy()
x = ticks * 5
fig, ax = plt.subplots(figsize=(7.2, 4.0))
styles = [
    ("baseline", "Baseline (model)", "#222222"),
    ("minor_key", "Minor key", NAVY),
    ("slower_tempo", "Slower tempo", GOLD),
    ("unfamiliar_symbol", "Unfamiliar cultural symbol", RED),
]
for key, label, colour in styles:
    ax.plot(x, decisions[key], color=colour, lw=2.0, label=label)
    if key != "baseline":
        fan_path = DATA / f"eeg_fan_{key.split('_')[0]}.csv"
        if fan_path.exists():
            fan = pd.read_csv(fan_path)
            values = fan.drop(columns=["variant"]).to_numpy()
            ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=colour, alpha=0.12, linewidth=0)
ax.set_ylim(0, 1)
ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
style(ax, "Continue listening: baseline and counterfactuals", "share choosing continue", "seconds into song")
ax.legend(loc="upper right", fontsize=7.5)
ax.text(0.02, 0.03, "model output, not observations", transform=ax.transAxes, fontsize=7, color=GRAY)
fig.tight_layout()
save(fig, "final-eeg-decisions.png")
