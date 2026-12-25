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
                    "source_sref",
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


_VOICE_MAKE_AXIS_KEYS = ("gender", "pitch", "age", "thickness", "husky", "brightness")
_VOICE_MAKE_STYLE_KEYS = ("energy", "tone")
_MAX_VOICE_MAKE_STATE_BYTES = 16 * 1024


def _clamp_int_range(val: Any, lo: int, hi: int, default: int = 0) -> int:
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _clamp_float_range(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return round(max(lo, min(hi, f)), 3)


def _sanitize_voice_make_state(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    try:
        encoded = json.dumps(raw, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError):
        return None
    if len(encoded) > _MAX_VOICE_MAKE_STATE_BYTES:
        raise ValueError("voice_make_state のサイズが大きすぎます。")

    sliders_raw = raw.get("sliders") if isinstance(raw.get("sliders"), dict) else {}
    sliders: dict[str, int] = {
        k: _clamp_int_range(sliders_raw.get(k, 0), -100, 100, 0)
        for k in _VOICE_MAKE_AXIS_KEYS
    }

    anchors_out: dict[str, dict[str, Any]] | None = None
    anchors_raw = raw.get("anchors")
    if isinstance(anchors_raw, dict):
        parsed_anchors: dict[str, dict[str, Any]] = {}
        for k in _VOICE_MAKE_AXIS_KEYS:
            a = anchors_raw.get(k)
            if not isinstance(a, dict):
                continue
            try:
                pos_seed = int(a["pos_seed"])
                neg_seed = int(a["neg_seed"])
            except (KeyError, TypeError, ValueError):
                continue
            if pos_seed < 0 or neg_seed < 0:
                continue
            max_gain = _clamp_float_range(a.get("max_gain", 0.30), 0.05, 1.0, 0.30)
            parsed_anchors[k] = {
                "pos_seed": pos_seed,
                "neg_seed": neg_seed,
                "max_gain": max_gain,
            }
        if parsed_anchors:
            anchors_out = parsed_anchors

    style_sliders_raw = raw.get("style_sliders") if isinstance(raw.get("style_sliders"), dict) else {}
    style_sliders = {
        k: _clamp_int_range(style_sliders_raw.get(k, 0), -100, 100, 0)
        for k in _VOICE_MAKE_STYLE_KEYS
    }

    dur_raw = raw.get("duration_scale")
    duration_scale: float | None = None
    if dur_raw is not None and str(dur_raw).strip() != "":
        duration_scale = _clamp_float_range(dur_raw, 0.5, 2.0, 1.05)

    raw_mode = str(raw.get("mode") or "").strip()
    mode = "from_zero" if raw_mode == "from_zero" else "refine"
    spice_seed = max(0, _clamp_int_range(raw.get("spice_seed", 0), 0, (1 << 64) - 1, 0))
    spice_ratio = _clamp_float_range(raw.get("spice_ratio", 0.0), 0.0, 0.4, 0.0)

    state: dict[str, Any] = {
        "version": _clamp_int_range(raw.get("version", 1), 1, 99, 1),
        "mode": mode,
        "spice_seed": spice_seed,
        "spice_ratio": spice_ratio,
        "base_seed": max(0, _clamp_int_range(raw.get("base_seed", 0), 0, (1 << 64) - 1, 0)),
        "base_temperature": _clamp_float_range(raw.get("base_temperature", 1.0), 0.2, 1.6, 1.0),
        "temperature": _clamp_float_range(raw.get("temperature", 1.0), 0.2, 1.6, 1.0),
        "sliders": sliders,
        "style_enabled": bool(raw.get("style_enabled", False)),
        "style_sliders": style_sliders,
        "duration_scale": duration_scale,
        "voice_stable": bool(raw.get("voice_stable", False)),
    }
    if anchors_out is not None:
        state["anchors"] = anchors_out
    return state


def save_to_library(
    generation_id: str,
    name: str,
    gender: str = "other",
    favorite: bool = False,
    memo: str = "",
    *,
    save_as_wav_ref: bool = False,
    save_as_speaker_embed: bool = False,
    embed_prior_mode: str = "p2_gmm_compat",
    clear_style_caption: bool = False,
    voice_make_state: dict[str, Any] | None = None,
    source_character_id: str | None = None,
    source_character_name: str | None = None,
) -> dict[str, Any]:
    if gender not in VALID_GENDERS:
        raise ValueError(f"Invalid gender: {gender}")
    if save_as_wav_ref and save_as_speaker_embed:
        raise ValueError("save_as_wav_ref と save_as_speaker_embed は同時に指定できません。")
    src_wav = wav_path_for(generation_id)
    if not src_wav.exists():
        raise FileNotFoundError(f"Generated WAV not found for {generation_id}")
    meta = load_temp_meta(generation_id)
    sanitized_vms = _sanitize_voice_make_state(voice_make_state)

    if save_as_speaker_embed:
        raw_sref = str(meta.get("sref") or "").strip()
        if not raw_sref:
            raise ValueError("sref 生成結果ではないため .speaker.safetensors として保存できません。")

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

    ref_kind = meta.get("ref_kind")
    ref_source = meta.get("ref_source")
    ref_filename = meta.get("ref_filename")
    ref_library_id = meta.get("ref_library_id")
    ref_sha256 = meta.get("ref_sha256")
    ref_temp_path = meta.get("ref_temp_path")
    ref_saved_file: str | None = None
    ref_saved_path: str | None = None
    source_sref_for_embed: str | None = None

    if save_as_speaker_embed:
        from .sref_pytorch import resolve_sref_embedding, save_speaker_embedding_file

        raw_sref = str(meta.get("sref") or "").strip()
        tokens, embed_meta = resolve_sref_embedding(
            raw_sref,
            prior_mode=embed_prior_mode,
            download=True,
        )
        if sanitized_vms is not None:
            embed_meta = {**embed_meta, "voice_make_state": sanitized_vms}
        LIBRARY_REFS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_embed = LIBRARY_REFS_DIR / f".tmp_{uuid.uuid4().hex[:10]}.speaker.safetensors"
        try:
            save_speaker_embedding_file(
                tokens,
                tmp_embed,
                sidecar_meta=embed_meta,
                write_sidecar=False,
            )
            digest = hashlib.sha256(tmp_embed.read_bytes()).hexdigest()
        finally:
            tmp_embed.unlink(missing_ok=True)
        dst_ref = LIBRARY_REFS_DIR / f"{digest}.speaker.safetensors"
        save_speaker_embedding_file(
            tokens,
            dst_ref,
            sidecar_meta=embed_meta,
            write_sidecar=True,
        )
        ref_kind = "speaker_embed"
        ref_filename = f"{safe_filename(name)}_v5.speaker.safetensors"
        ref_source = "upload"
        ref_library_id = None
        ref_sha256 = digest
        ref_saved_file = dst_ref.name
        ref_saved_path = str(dst_ref)
        source_sref_for_embed = str(embed_meta.get("sref") or raw_sref)
    elif save_as_wav_ref:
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

    shutil.copy2(src_wav, dst_wav)
    sample_rate, duration_sec = _audio_info(dst_wav)

    effective_style_caption = (
        None if clear_style_caption else ((str(meta.get("style_caption") or "").strip()) or None)
    )
    suppress_direct_voice = save_as_wav_ref or save_as_speaker_embed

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
        "voice_caption": None if suppress_direct_voice else meta.get("voice_caption"),
        "style_caption": effective_style_caption,
        "sref": None if suppress_direct_voice else meta.get("sref"),
        "ref_kind": ref_kind,
        "ref_filename": ref_filename,
        "ref_source": ref_source,
        "ref_library_id": ref_library_id,
        "ref_sha256": ref_sha256,
        "ref_saved_file": ref_saved_file,
        "ref_saved_path": ref_saved_path,
        "params": meta.get("params") or {},
    }
    if save_as_speaker_embed:
        record["saved_as_speaker_embed"] = True
        record["source_engine"] = meta.get("engine")
        if source_sref_for_embed:
            record["source_sref"] = source_sref_for_embed
    if save_as_wav_ref:
        record["saved_as_wav_ref"] = True
        record["source_engine"] = meta.get("engine")
        if meta.get("sref"):
            record["source_sref"] = meta.get("sref")
        if source_character_id:
            record["source_character_id"] = source_character_id
        if source_character_name:
            record["source_character_name"] = source_character_name
    if sanitized_vms is not None:
        record["voice_make_state"] = sanitized_vms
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
