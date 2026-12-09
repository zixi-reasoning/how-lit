"""Download the public EEG + music + preference data used in docs/final/eeg.

Dataset
    MUSIN-G (Music Listening - Genre EEG dataset), OpenNeuro ds003774,
    version 1.0.2.  Krishna Prasad Miyapuram et al., 2021.
    20 participants, 12 songs, 129 EEG channels, 250 Hz, 12 sessions per
    participant, enjoyment and familiarity ratings on a 1-5 scale.
    Licence: CC0.  OpenNeuro permits immediate public download.

This script downloads the behavioural table for all 20 participants and the
raw EEG for three participants (36 sessions).  The three-participant subset is
used for EEG features; all 20 participants' ratings are used to calibrate the
8192-agent decision model.  The subset is stated in the chapter.

Run from the repository root:
    python3 scripts/final/eeg/fetch_eeg.py
"""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "eeg"
DATA = ROOT / "data"
RAW.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

BASE = "https://s3.amazonaws.com/openneuro.org/ds003774"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
SUBJECTS = ["001", "002", "003"]
ACCESS = "2026-12-09"


def get(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as response:
        path.write_bytes(response.read())


def main() -> None:
    for name, url in [
        ("README", f"{BASE}/README"),
        ("dataset_description.json", f"{BASE}/dataset_description.json"),
        ("behavioural_data.tsv", f"{BASE}/stimuli/Behavioural_data"),
    ]:
        get(url, RAW / name)
        print("got", name)

    rows = []
    for subject in SUBJECTS:
        for session in range(1, 13):
            ses = f"ses-{session:02d}"
            stem = f"sub-{subject}_{ses}_task-MusicListening_run-{session}"
            folder = RAW / f"sub-{subject}" / ses
            folder.mkdir(parents=True, exist_ok=True)
            for suffix in ["eeg.set", "events.tsv", "channels.tsv"]:
                url = f"{BASE}/sub-{subject}/{ses}/eeg/{stem}_{suffix}"
                path = folder / f"{stem}_{suffix}"
                get(url, path)
            eeg = folder / f"{stem}_eeg.set"
            rows.append([subject, session, eeg.stat().st_size, str(eeg.relative_to(ROOT))])
        print("subject", subject, "downloaded")

    with (DATA / "eeg_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "session", "eeg_bytes", "path", "access_date"])
        for row in rows:
            writer.writerow(row + [ACCESS])
    print("wrote", DATA / "eeg_manifest.csv", len(rows), "sessions")


if __name__ == "__main__":
    main()
