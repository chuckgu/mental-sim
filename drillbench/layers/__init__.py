"""Synthetic L4 soft-tissue experiments. No hardware or clinical interface."""

from ..navigation import BASE, DEVELOPMENT, HELD_OUT

ROOT = BASE / "runs/v13"
WEB = BASE / "web/v13"
WORK = BASE / ".build/v13"
CASES = DEVELOPMENT + HELD_OUT
TAGS = ("dura", "root", "ligament", "muscle")
