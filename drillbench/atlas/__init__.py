"""Multi-scan simulation fixtures. No clinical or hardware interfaces."""

from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
ASSETS = BASE / "assets/v9"
ROOT = BASE / "runs/v9"
WEB = BASE / "web/v9"
WORK = BASE / ".build/v9"
CASES = ("005", "004", "008", "015", "031", "033", "034", "056")
