"""Общие пути и ключи пар «выдача — объявление»."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / ".rank-cache"
KEYS = ["search_id", "item_id"]
