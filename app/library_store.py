from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf

from .config import LIBRARY_DIR, LIBRARY_REFS_DIR
from .temp_store import load_temp_meta, wav_path_for

VALID_GENDERS = ("male", "female", "other")
_WIN_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_filename(name: str) -> str:
    """Sanitize name for Windows filenames while preserving Japanese characters."""
    cleaned = _WIN_FORBIDDEN_RE.sub("_", (name or "").strip())
    cleaned = re.sub(r"[\s]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip(" ._")
    if not cleaned:
        cleaned = "voice"
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"{cleaned}_"
    if len(cleaned) > 60:
        cleaned = cleaned[:60].rstrip(" ._") or "voice"
    return cleaned


def _item_json_paths() -> list[Path]:
    paths: list[Path] = []
    for gender in VALID_GENDERS:
        gdir = LIBRARY_DIR / gender
        if gdir.exists():
            paths.extend(gdir.glob("*.json"))
    return paths


def _find_item_json(item_id: str) -> Path:
    for p in _item_json_paths():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("id") == item_id:
                return p
        except Exception:
            continue
    raise FileNotFoundError(f"Library item not found: {item_id}")


def _audio_info(wav_path: Path) -> tuple[int, float]:
    info = sf.info(str(wav_path))
    duration = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    return int(info.samplerate), round(duration, 3)


def list_library(
    gender: str = "all",
    favorite: bool = False,
    query: str = "",
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    q = (query or "").strip().lower()
    for p in _item_json_paths():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        item_gender = data.get("gender", "other")
        if gender in VALID_GENDERS and item_gender != gender:
            continue
        if favorite and not data.get("favorite", False):
            continue
        if q:
            haystack = " ".join(
                str(data.get(k) or "")
                for k in (
                    "name",
                    "memo",
                    "voice_caption",
                    "style_caption",
                    "sref",
                    "ref_filename",
                    "text",
                    "engine",
                )
            ).lower()
            if q not in haystack:
                continue
        wav_path = p.with_suffix(".wav")
        if not wav_path.exists():
            continue
        data["wav_path"] = str(wav_path)
        data["audio_url"] = f"/api/library/{data['id']}/audio"
        items.append(data)

    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items


def get_library_item(item_id: str) -> dict[str, Any]:
    json_path = _find_item_json(item_id)
    wav_path = json_path.with_suffix(".wav")
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file missing for item {item_id}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["wav_path"] = str(wav_path)
    data["audio_url"] = f"/api/library/{data['id']}/audio"
    return data


def _persist_reference_file(
    ref_temp_path: str, ref_kind: str, ref_sha256: str | None
) -> tuple[Path, str] | None:
    src = Path(ref_temp_path)
    if not src.is_file():
        return None
    digest = ref_sha256 or hashlib.sha256(src.read_bytes()).hexdigest()
    if ref_kind == "wav":
        suffix = ".wav"
    elif ref_kind == "speaker_embed":
        suffix = ".speaker.safetensors"
    else:
        suffix = ".voice.gguf"
    LIBRARY_REFS_DIR.mkdir(parents=True, exist_ok=True)
    dst = LIBRARY_REFS_DIR / f"{digest}{suffix}"
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst, digest


def save_to_library(
    generation_id: str,
    name: str,
    gender: str = "other",
    favorite: bool = False,
    memo: str = "",
    *,
    save_as_wav_ref: bool = False,
    source_character_id: str | None = None,
    source_character_name: str | None = None,
) -> dict[str, Any]:
    if gender not in VALID_GENDERS:
        raise ValueError(f"Invalid gender: {gender}")
    src_wav = wav_path_for(generation_id)
    if not src_wav.exists():
        raise FileNotFoundError(f"Generated WAV not found for {generation_id}")
    meta = load_temp_meta(generation_id)

    now = datetime.now(timezone.utc).astimezone()
    ts = now.strftime("%Y%m%d_%H%M%S")
    base = f"{safe_filename(name)}_{ts}"
    target_dir = LIBRARY_DIR / gender
    target_dir.mkdir(parents=True, exist_ok=True)

    dst_wav = target_dir / f"{base}.wav"
    dst_json = target_dir / f"{base}.json"
    idx = 1
    while dst_wav.exists() or dst_json.exists():
        idx += 1
        dst_wav = target_dir / f"{base}_{idx}.wav"
        dst_json = target_dir / f"{base}_{idx}.json"

    shutil.copy2(src_wav, dst_wav)
    sample_rate, duration_sec = _audio_info(dst_wav)

    ref_kind = meta.get("ref_kind")
    ref_source = meta.get("ref_source")
    ref_filename = meta.get("ref_filename")
    ref_library_id = meta.get("ref_library_id")
    ref_sha256 = meta.get("ref_sha256")
    ref_temp_path = meta.get("ref_temp_path")
    ref_saved_file: str | None = None
    ref_saved_path: str | None = None

    if save_as_wav_ref:
        ref_kind = None
        ref_source = None
        ref_filename = None
        ref_library_id = None
        ref_sha256 = None
        ref_saved_file = None
        ref_saved_path = None
    elif ref_kind in ("wav", "speaker_embed", "voice_gguf") and (
        ref_source == "upload" or ref_kind in ("speaker_embed", "voice_gguf")
    ):
        persisted = (
            _persist_reference_file(str(ref_temp_path), str(ref_kind), ref_sha256)
            if ref_temp_path
            else None
        )
        if persisted is None and ref_library_id and ref_kind in ("speaker_embed", "voice_gguf"):
            try:
                parent_item = get_library_item(str(ref_library_id))
                parent_saved = parent_item.get("ref_saved_file")
                parent_path = (
                    (LIBRARY_REFS_DIR / Path(str(parent_saved)).name)
                    if parent_saved
                    else (Path(str(parent_item["ref_saved_path"])) if parent_item.get("ref_saved_path") else None)
                )
                if parent_path is not None and parent_path.is_file():
                    persisted = _persist_reference_file(str(parent_path), str(ref_kind), ref_sha256)
            except Exception:
                persisted = None
        if persisted is not None:
            dst_ref, digest = persisted
            ref_saved_file = dst_ref.name
            ref_saved_path = str(dst_ref)
            ref_sha256 = digest

    item_id = uuid.uuid4().hex[:12]
    record: dict[str, Any] = {
        "id": item_id,
        "name": (name or "").strip() or dst_wav.stem,
        "gender": gender,
        "favorite": bool(favorite),
        "memo": (memo or "").strip(),
        "created_at": now.isoformat(),
        "wav_file": dst_wav.name,
        "wav_path": str(dst_wav),
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "engine": meta.get("engine"),
        "model_id": meta.get("model_id"),
        "text": meta.get("text"),
        "voice_caption": None if save_as_wav_ref else meta.get("voice_caption"),
        "style_caption": meta.get("style_caption"),
        "sref": None if save_as_wav_ref else meta.get("sref"),
        "ref_kind": ref_kind,
        "ref_filename": ref_filename,
        "ref_source": ref_source,
        "ref_library_id": ref_library_id,
        "ref_sha256": ref_sha256,
        "ref_saved_file": ref_saved_file,
        "ref_saved_path": ref_saved_path,
        "params": meta.get("params") or {},
    }
    if save_as_wav_ref:
        record["saved_as_wav_ref"] = True
        record["source_engine"] = meta.get("engine")
        if meta.get("sref"):
            record["source_sref"] = meta.get("sref")
        if source_character_id:
            record["source_character_id"] = source_character_id
        if source_character_name:
            record["source_character_name"] = source_character_name
    dst_json.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record["audio_url"] = f"/api/library/{item_id}/audio"
    return record


def update_library_item(
    item_id: str,
    *,
    name: str | None = None,
    gender: str | None = None,
    favorite: bool | None = None,
    memo: str | None = None,
) -> dict[str, Any]:
    json_path = _find_item_json(item_id)
    wav_path = json_path.with_suffix(".wav")
    data = json.loads(json_path.read_text(encoding="utf-8"))

    if name is not None:
        cleaned = name.strip()
        if cleaned:
            data["name"] = cleaned
    if favorite is not None:
        data["favorite"] = bool(favorite)
    if memo is not None:
        data["memo"] = memo.strip()

    if gender is not None and gender != data.get("gender"):
        if gender not in VALID_GENDERS:
            raise ValueError(f"Invalid gender: {gender}")
        new_dir = LIBRARY_DIR / gender
        new_dir.mkdir(parents=True, exist_ok=True)
        new_wav = new_dir / wav_path.name
        new_json = new_dir / json_path.name
        if new_wav.exists() or new_json.exists():
            stem = wav_path.stem
            idx = 2
            while (new_dir / f"{stem}_{idx}.wav").exists() or (new_dir / f"{stem}_{idx}.json").exists():
                idx += 1
            new_wav = new_dir / f"{stem}_{idx}.wav"
            new_json = new_dir / f"{stem}_{idx}.json"
        if wav_path.exists():
            shutil.move(str(wav_path), str(new_wav))
        json_path.unlink(missing_ok=True)
        data["gender"] = gender
        data["wav_file"] = new_wav.name
        data["wav_path"] = str(new_wav)
        json_path = new_json

    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    data["audio_url"] = f"/api/library/{item_id}/audio"
    return data


def delete_library_item(item_id: str) -> None:
    json_path = _find_item_json(item_id)
    wav_path = json_path.with_suffix(".wav")
    wav_path.unlink(missing_ok=True)
    json_path.unlink(missing_ok=True)


def get_library_audio_path(item_id: str) -> tuple[Path, str]:
    json_path = _find_item_json(item_id)
    wav_path = json_path.with_suffix(".wav")
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file missing for item {item_id}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return wav_path, data.get("wav_file") or wav_path.name
