"""8192-agent group model for docs/final/education.

Run from the repository root:
    python3 scripts/final/education/group.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "final"))

from group_common import run_topic  # noqa: E402


if __name__ == "__main__":
    run_topic("education")
