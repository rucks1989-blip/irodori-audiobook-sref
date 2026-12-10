from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import TEMP_DIR

MAX_TEMP_ITEMS = 60


def _meta_path(gen_id: str) -> Path:
    return TEMP_DIR / f"{gen_id}.json"


def wav_path_for(gen_id: str) -> Path:
    safe = "".join(c for c in gen_id if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError("Invalid generation_id")
    return TEMP_DIR / f"{safe}.wav"


def save_temp_meta(gen_id: str, meta: dict[str, Any]) -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    payload = {**meta, "generation_id": gen_id, "created_ts": time.time()}
    _meta_path(gen_id).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cleanup_old_temp()


def load_temp_meta(gen_id: str) -> dict[str, Any]:
    path = _meta_path(gen_id)
    if not path.exists():
        raise FileNotFoundError(f"Temp generation metadata not found: {gen_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def cleanup_old_temp(max_items: int = MAX_TEMP_ITEMS) -> None:
    if not TEMP_DIR.exists():
        return
    metas = sorted(
        (p for p in TEMP_DIR.glob("*.json") if not p.name.startswith("_")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_meta in metas[max_items:]:
        old_wav = old_meta.with_suffix(".wav")
        try:
            old_meta.unlink(missing_ok=True)
            old_wav.unlink(missing_ok=True)
        except OSError:
            pass
